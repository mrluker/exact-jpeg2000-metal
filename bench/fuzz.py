"""Fuzz the GPU decoder: mutated JPEG 2000 files must give a decline or OpenJPEG's exact samples, never anything else.

python -I bench/fuzz.py --seeds <dir> --cases N --seed S --out <json> --lib <libopenjp2> [--workers 2]
                        [--timeout 20] [--start 0] [--t1 shared|wpb|wpb8|il] [--api decode|batch]

exact-gpu-jpeg2000's bench/fuzz.py (the same mutations, cases and checks) with this library's GPU path
(_decode.decode), or with --api the public calls: "decode" (decode(data, prefer="gpu")) or "batch"
(decode_batch([known-good, case, known-good], prefer="gpu")). --lib names the reference OpenJPEG (built with
-ffp-contract=off). With --api a file decode() rejects must be one OpenJPEG rejects too, a file it decodes must
equal OpenJPEG's decode, and in a batch both known-good results must be unchanged; the rest of the description
holds, with "declined" meaning "rejected by both" (with DecodeError, the public error: an internal exception
escaping a public call is a finding, API-INTERNAL-ERROR-ESCAPED). Also findings with --api: a rejection whose
reason is that OpenJPEG failed without a message (OPENJPEG-SILENT: in practice an allocation the memory limit should
have refused; not when the limit's own JP2 box walk predicts that OpenJPEG's box walk refuses the file, since some of
its box readers fail silently before any such allocation), and a file OpenJPEG decoded although the memory limit
refuses it or cannot read its headers (guard_bypassed). A decline's full reason is checked for the denormal decline
("tiny": counted in the summary as "tiny_declines").

Each case is a deterministic mutation (seed, case index) of one seed file: bit flips, byte overwrites, truncation,
insertion, deletion, mutations aimed at the marker segments or at the packet data, extreme 16-bit fields, and
duplicated ranges. A worker process decodes it with the GPU path:
- declined (Unsupported / CodestreamError / GpuDeclined): fine;
- an image: it is compared with OpenJPEG's decode of the same bytes (bench/refhash.py: the image box, every
  component's size, offset, subsampling, precision and signedness, and every sample); identical is fine, anything
  else is a finding;
- any other exception, a Metal error, the worker dying, or a case running past --timeout: a finding.
After every 200 cases each worker decodes a known-good seed and checks it, to catch state left broken.
Before its first case each worker decodes the known-good seed through every Tier-1 kernel, so that the GPU kernels
are compiled (Metal compiles them on first use) before any case is timed: compiling is not a hang. A worker that is
not ready within --warm-timeout stops the run.
--t1 forces one Tier-1 kernel (the seeds are small, so without it they all take the shared-memory kernel).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

MUTATORS = ["bitflip", "bytes", "truncate", "insert", "delete", "header", "body", "field16", "duplicate", "multi"]


def mutate(data: bytes, rng: random.Random):
    b = bytearray(data)
    n = len(b)
    kind = rng.choice(MUTATORS)
    if n < 4:                          # nothing left to mutate safely: append random bytes instead
        b += bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        return bytes(b), "tiny"
    sod = data.find(b"\xff\x93")
    hdr_end = sod if sod > 0 else min(n, 256)

    def flip(lo, hi, k):
        for _ in range(k):
            if hi > lo:
                i = rng.randrange(lo, hi)
                b[i] ^= 1 << rng.randrange(8)
    if kind == "bitflip":
        flip(0, n, rng.randint(1, 8))
    elif kind == "bytes":
        for _ in range(rng.randint(1, 6)):
            b[rng.randrange(n)] = rng.randrange(256)
    elif kind == "truncate":
        b = b[:rng.randrange(1, n)]
    elif kind == "insert":
        i = rng.randrange(n)
        b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
    elif kind == "delete":
        i = rng.randrange(n)
        del b[i:i + rng.randint(1, 32)]
    elif kind == "header":
        flip(2, hdr_end, rng.randint(1, 3))
    elif kind == "body":
        lo = hdr_end + 2 if sod > 0 else 0
        flip(lo, n, rng.randint(1, 4))
        if rng.random() < 0.3 and n > lo + 2:
            i = rng.randrange(lo, n - 1)
            b[i] = 0xFF
            b[i + 1] = rng.choice([0x90, 0x91, 0x92, 0x93, 0xD9, 0x8F, 0xFF])
    elif kind == "field16":
        if hdr_end > 4:
            i = rng.randrange(2, hdr_end - 1)
            v = rng.choice([0, 1, 0x7FFF, 0x8000, 0xFFFF, rng.randrange(65536)])
            b[i], b[i + 1] = v >> 8, v & 0xFF
    elif kind == "duplicate":
        i = rng.randrange(n)
        j = min(n, i + rng.randint(1, 64))
        k = rng.randrange(n)
        b[k:k] = b[i:j]
    elif kind == "multi":
        for _ in range(rng.randint(2, 4)):
            b = bytearray(mutate(bytes(b), rng)[0])
    return bytes(b), kind


def comp_hash(comps):
    h = hashlib.sha256()
    for c in comps:
        a = c.get() if hasattr(c, "get") else c
        h.update(repr(a.shape).encode())
        h.update(a.astype("<i4").tobytes())
    return h.hexdigest()


def worker(conn, seeds, rng_seed, good, t1_route=None, api=None, lib=None):
    import refhash
    import exact_jpeg2000_metal as ej
    from exact_jpeg2000_metal import _decode, _host, _openjpeg, _t1, _codestream as csp
    _openjpeg.load(lib)
    seed_data = [open(p, "rb").read() for p in seeds]
    good_data = open(good, "rb").read()
    good_hash = refhash.ref_hash(_openjpeg.decode(good_data))

    def api_hash(img):
        return refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)

    class Rejected(Exception):
        """The public call rejected the file with its public error (DecodeError)."""

    # what counts as a decline: the GPU path's own exceptions; for the public calls only their public error (an
    # internal Unsupported, CodestreamError or GpuDeclined escaping decode() or decode_batch() is a finding)
    declined_types = (Rejected,) if api else (csp.Unsupported, csp.CodestreamError, _host.GpuDeclined)
    internal_types = (csp.Unsupported, csp.CodestreamError, _host.GpuDeclined)

    class _Img:                                # an API result in the form refhash.gpu_hash takes
        def __init__(self, h, bypass=False):
            self.h = h
            self.bypass = bypass                # decoded by OpenJPEG although the memory limit refuses it

    def header_refused(data):
        """OpenJPEG's JP2 box walk refuses the file, as the memory limit's own walk (jp2_for_guard) predicts: some of
        its box readers fail without a message (a truncated pclr, a second pclr or cdef), before any allocation that
        depends on the codestream. A silent failure there is a rejection, not a missed allocation."""
        return data[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n" and csp.jp2_for_guard(data) is None

    def bypassed(img, data, threads):
        """OpenJPEG decoded the file although the memory limit refuses it, or could not read its headers at all (a
        file OpenJPEG decodes must have headers the limit reads: otherwise nothing bounds what it allocates)."""
        if img.path != "cpu":
            return False
        need = ej._image_bytes(data, "narrow", threads=threads)
        return need is None or need > ej._max_image_bytes()

    def gpu(data):
        if api is None:
            return _decode.decode(data, route=t1_route), None
        if api == "decode":
            try:
                img = ej.decode(data, prefer="gpu")
                return _Img(api_hash(img), bypassed(img, data, os.cpu_count() or 1)), None
            except ej.DecodeError as e:
                raise Rejected(f"rejected: {e}") from e
        out = ej.decode_batch([good_data, data, good_data], prefer="gpu", cpu_workers=1)
        nb = None if all(isinstance(o, ej.Image) and api_hash(o) == good_hash for o in (out[0], out[2])) \
            else "known-good neighbour WRONG in the batch"
        if isinstance(out[1], ej.DecodeError):
            raise Rejected(f"rejected: {out[1]}")
        return _Img(api_hash(out[1]), bypassed(out[1], data, 1)), nb

    class RefUnsafe(Exception):
        """The reference is not called: OpenJPEG 2.5.4 would write outside a buffer on this file
        (_alloc.openjpeg_overflow; its result is undefined and the worker could end). The public calls refuse it."""

    class RefRefuses(Exception):
        """The reference is not called: OpenJPEG would allocate more than decode()'s memory limit (it allocates the
        whole image first, and macOS would end the worker)."""

    def ref_decode(data):
        if ej._unsafe(data):
            raise RefUnsafe(ej._unsafe(data))
        need = ej._image_bytes(data)
        if need is not None and need > ej._max_image_bytes():
            raise RefRefuses(f"{need} bytes > {ej._max_image_bytes()}")
        return _openjpeg.decode(data)

    def same(img, ref):
        h = img.h if isinstance(img, _Img) else refhash.gpu_hash(img)
        return h == refhash.ref_hash(ref)
    try:                                       # compile every kernel this mode can use before any case is timed
        for r in ("wpb", "wpb8", "il", "shared32", "shared16", "shared"):
            try:
                _decode.decode(good_data, route=r)
            except _host.GpuDeclined:          # shared16 on a seed beyond its 16-bit rule: compiled anyway
                pass
        gpu(good_data)
        conn.send(("ready", None, None))
    except Exception as e:                     # noqa: BLE001
        conn.send(("ready", None, f"{type(e).__name__}: {e}"))
        return
    done = 0
    while True:
        msg = conn.recv()
        if msg is None:
            return
        idx = msg
        rng = random.Random(rng_seed * 1_000_003 + idx)
        si = rng.randrange(len(seed_data))
        data, kind = mutate(seed_data[si], rng)
        t_case = time.time()
        rec = {"case": idx, "seed": os.path.basename(seeds[si]), "kind": kind, "bytes": len(data)}
        conn.send(("stage", idx, "gpu"))
        try:
            img, nb_status = gpu(data)
            if nb_status:
                rec["known_good"] = nb_status
            if getattr(img, "bypass", False):
                rec["guard_bypassed"] = True
            conn.send(("stage", idx, "ref"))
            try:
                ref = ref_decode(data)
                rec["status"] = "identical" if same(img, ref) else "DIFFERENT"
            except RefUnsafe as e:             # the GPU path decoded it (only the internal path: the public calls
                rec["status"] = "unsafe"       # refuse it); OpenJPEG's own result is undefined: not compared
                rec["detail"] = str(e)
            except RefRefuses as e:            # an image decoded where the reference cannot be run: a finding
                rec["status"] = "GPU-DECODED-REF-TOO-LARGE"
                rec["detail"] = str(e)
            except _openjpeg.OpenJPEGError as e:
                rec["status"] = "GPU-DECODED-REF-FAILED"
                rec["detail"] = str(e)[:200]
        except declined_types as e:
            rec["status"] = "declined"
            rec["detail"] = f"{type(e).__name__}: {str(e)[:120]}"
            rec["tiny"] = "below 2^-90" in str(e)
            if api is not None and _openjpeg.SILENT in str(e) and not header_refused(data):
                rec["status"] = "OPENJPEG-SILENT"   # an allocation failed in OpenJPEG: the memory limit missed it
            elif api is not None:              # decode() rejected it: OpenJPEG must reject it too
                conn.send(("stage", idx, "ref"))
                try:
                    ref_decode(data)
                    rec["status"] = "API-REJECTED-REF-DECODED"
                except RefRefuses:             # decode() refused it and OpenJPEG cannot be run on it: both refuse
                    rec["status"] = "both_refuse"
                except RefUnsafe:              # decode() refused it; OpenJPEG would write out of bounds: not run
                    rec["status"] = "unsafe"
                except _openjpeg.OpenJPEGError:
                    pass
        except internal_types:                         # only reached with --api: an internal error escaped
            rec["status"] = "API-INTERNAL-ERROR-ESCAPED"
            rec["detail"] = traceback.format_exc()[-800:]
        except Exception:                              # noqa: BLE001
            rec["status"] = "CRASH"
            rec["detail"] = traceback.format_exc()[-800:]
        done += 1
        if done % 200 == 0:
            conn.send(("stage", idx, "known-good"))
            try:
                g = _decode.decode(good_data, route=t1_route) if api is None else ej.decode(good_data, prefer="gpu")
                if (refhash.gpu_hash(g) if api is None else api_hash(g)) != good_hash:
                    rec["known_good"] = "WRONG"
            except Exception:                          # noqa: BLE001
                rec["known_good"] = "FAILED: " + traceback.format_exc()[-300:]
        if data:
            rec["sha256"] = hashlib.sha256(data).hexdigest()[:16]
        rec["seconds"] = round(time.time() - t_case, 3)
        conn.send(("done", idx, rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--cases", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--warm-timeout", type=float, default=900.0, help="seconds a worker may take to compile the kernels")
    ap.add_argument("--keep", default="", help="folder to save the bytes of every finding")
    ap.add_argument("--t1", choices=["shared", "wpb", "wpb8", "il"], default=None)
    ap.add_argument("--lib", required=True, help="the reference libopenjp2 2.5.4 (-ffp-contract=off)")
    ap.add_argument("--api", choices=["decode", "batch"], default=None,
                    help="fuzz the public decode() or decode_batch() instead of the GPU path")
    a = ap.parse_args()
    seeds = sorted(os.path.join(a.seeds, f) for f in os.listdir(a.seeds) if f.endswith((".j2k", ".jp2", ".j2c")))
    good = seeds[0]
    ctx = mp.get_context("spawn")
    todo = list(range(a.start, a.start + a.cases))
    results, findings = {}, []
    counts = {}
    declines = {}
    tiny = [0]
    slowest = [0.0]                            # the longest finished case, against --timeout

    def start_worker():
        pc, cc = ctx.Pipe()
        p = ctx.Process(target=worker, args=(cc, seeds, a.seed, good, a.t1, a.api, a.lib), daemon=True)
        p.start()
        if not pc.poll(a.warm_timeout):
            p.kill()
            raise SystemExit(f"a fuzz worker was not ready within {a.warm_timeout} s (compiling the kernels)")
        kind, _, err = pc.recv()
        if err:
            p.kill()
            raise SystemExit(f"a fuzz worker failed on the known-good seed: {err}")
        return {"p": p, "conn": pc, "case": None, "since": None, "stage": None}

    ws = [start_worker() for _ in range(a.workers)]
    t0 = time.time()
    last_print = 0
    while todo or any(w["case"] is not None for w in ws):
        for k, w in enumerate(ws):
            if w["case"] is None and todo:
                w["case"] = todo.pop(0)
                w["since"] = time.time()
                w["stage"] = "sent"
                w["conn"].send(w["case"])
            if w["case"] is None:
                continue
            dead = not w["p"].is_alive()
            timed_out = time.time() - w["since"] > a.timeout
            if w["conn"].poll(0.01):
                try:
                    kind, idx, payload = w["conn"].recv()
                except EOFError:
                    dead = True
                else:
                    if kind == "stage":
                        w["stage"] = payload
                        continue
                    results[idx] = payload
                    slowest[0] = max(slowest[0], payload.get("seconds", 0.0))
                    st = payload["status"]
                    counts[st] = counts.get(st, 0) + 1
                    if st == "declined":
                        why = (payload.get("detail") or "")[:72]
                        declines[why] = declines.get(why, 0) + 1
                        tiny[0] += bool(payload.get("tiny"))
                    if st not in ("declined", "identical", "both_refuse", "unsafe") or payload.get("known_good") \
                            or payload.get("guard_bypassed"):
                        findings.append(payload)
                    w["case"] = None
                    continue
            if dead or timed_out:
                idx = w["case"]
                rec = {"case": idx, "status": "HANG" if timed_out and not dead else "WORKER-DIED",
                       "stage": w["stage"], "seconds": round(time.time() - w["since"], 1)}
                if rec["stage"] == "ref":
                    rec["note"] = "OpenJPEG itself (the reference) died or hung on this input"
                results[idx] = rec
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                findings.append(rec)
                try:
                    w["p"].kill()
                except Exception:                      # noqa: BLE001
                    pass
                ws[k] = start_worker()
        if time.time() - last_print > 10:
            last_print = time.time()
            print(f"{len(results)}/{a.cases} cases, {time.time() - t0:.0f} s: {counts}", flush=True)
    for w in ws:
        try:
            w["conn"].send(None)
        except Exception:                              # noqa: BLE001
            pass
    summary = {"cases": a.cases, "start": a.start, "seed": a.seed, "t1_route": a.t1 or "by passes",
               "api": a.api, "poison": os.environ.get("EJ2KM_POISON") == "1", "tiny_declines": tiny[0],
               "timeout": a.timeout, "slowest_case_seconds": round(slowest[0], 3),
               "seeds": [os.path.basename(s) for s in seeds],
               "seconds": round(time.time() - t0, 1), "counts": counts,
               "declines": dict(sorted(declines.items(), key=lambda kv: -kv[1])), "findings": findings}
    json.dump(summary, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("findings", "declines")}, indent=1))
    print(f"both refuse (decode() refused; OpenJPEG would exceed the memory limit, not run): "
          f"{counts.get('both_refuse', 0)}")
    print(f"slowest case: {summary['slowest_case_seconds']} s of {a.timeout} s")
    print(f"findings: {len(findings)}")
    for f in findings[:20]:
        print(" ", {k: v for k, v in f.items() if k != "detail"}, (f.get("detail") or "")[:300])
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
