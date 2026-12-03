"""The self-check: does this GPU, with this macOS and Metal compiler, compute OpenJPEG's float expressions with one
IEEE rounding per operation?

The result is kept in a cache file keyed on everything that could change the answer: the macOS build, the GPU's
name and family, the versions of the Metal framework and of the Metal and GPU compilers, the bridge ABI and this
check's own source. Any change (an OS update brings a new compiler) runs the check again. A failed check sends
every lossy (9/7) decode to OpenJPEG; integer (5/3) decodes do not depend on it.

Denormal results are recorded apart: Apple GPUs flush them to zero, where OpenJPEG on the CPU keeps them, so the
decoder declines a 9/7 file whose values could reach that range (see docs). They are not a pass/fail case.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import plistlib
import time

import numpy as np

from . import _metal

N_CASES = 1 << 16
SEED = 20261202
LIFT = np.array([0.443506852, 0.882911075, -0.052980118, -1.586134342], np.float32)
F = np.float32
OPS = ["lift", "lift_edge", "scale_K", "scale_two_invK", "ict_r", "ict_g", "ict_b", "dequant", "denormal",
       "add_sub", "divide"]
HERE = os.path.dirname(os.path.abspath(__file__))
SHADER = os.path.join(HERE, "shaders", "selfcheck.metal")
CACHE_VERSION = 1


def _plist(path, key):
    try:
        with open(path, "rb") as fh:
            return str(plistlib.load(fh).get(key, "?"))
    except (OSError, plistlib.InvalidFileException, ValueError):
        return "?"


def environment() -> dict:
    """What the cache key is made of (no user or machine names)."""
    pf = "/System/Library/PrivateFrameworks"
    mtlc = sorted(glob.glob(f"{pf}/MTLCompiler.framework/Versions/*/Resources/version.plist"))
    env = {
        "macos_version": _plist("/System/Library/CoreServices/SystemVersion.plist", "ProductVersion"),
        "macos_build": _plist("/System/Library/CoreServices/SystemVersion.plist", "ProductBuildVersion"),
        "metal_framework": _plist("/System/Library/Frameworks/Metal.framework/Versions/A/Resources/version.plist",
                                  "SourceVersion"),
        "mtl_compiler": [p.split("/Versions/")[1].split("/")[0] + ":" + _plist(p, "SourceVersion") for p in mtlc],
        "agx_compiler": _plist(f"{pf}/AGXCompilerCore.framework/Versions/A/Resources/version.plist", "SourceVersion"),
        "bridge_abi": _metal.ABI,
    }
    if _metal.available():
        d = _metal.device_info()
        env["gpu"] = d["name"]
        env["apple_family"] = d["apple_family"]
    with open(SHADER, "rb") as fh:
        src = fh.read()
    with open(os.path.abspath(__file__), "rb") as fh:
        me = fh.read()
    env["check_source"] = hashlib.sha256(src + b"\0" + me).hexdigest()[:16]
    return env


def _key(env):
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()


def _cases():
    rng = np.random.default_rng(SEED)
    n = N_CASES
    l = rng.uniform(-4096, 4096, n).astype(F)
    r = rng.uniform(-4096, 4096, n).astype(F)
    x = (rng.uniform(1, 2, n) * np.exp2(rng.integers(-12, 4, n))).astype(F)   # step sizes
    iin = rng.integers(-(1 << 26), 1 << 26, n).astype(np.int32)
    w = rng.uniform(-4096, 4096, n).astype(F)
    # cancellation, so a fused multiply-add or a reordering shows up in the low bits of a small result
    noise = rng.uniform(-1, 1, n).astype(F)
    i = np.arange(n)
    c = LIFT[i & 3]
    k = i % 3
    w[k == 0] = (-((l + r) * c) + noise)[k == 0]
    w[k == 1] = (-(r * F(1.402)) + noise)[k == 1]
    w[i % 7 == 0] += F(0.5) - (w[i % 7 == 0] % F(1))            # some exact halves for rint
    return w, l, r, x, iin


def expected(w, l, r, x, iin):
    """NumPy float32: one rounding per operation, in OpenJPEG's order."""
    c = LIFT[np.arange(len(w)) & 3]
    out = np.zeros((len(w), 12), F)
    out[:, 0] = w + ((l + r) * c)
    c2 = c + c
    out[:, 1] = w + (l * c2)
    out[:, 2] = w * F(1.230174105)
    out[:, 3] = w * F(1.625732422)
    out[:, 4] = w + (r * F(1.402))
    out[:, 5] = (w - (l * F(0.34413))) - (r * F(0.71414))
    out[:, 6] = w + (l * F(1.772))
    out[:, 7] = iin.astype(F) * x
    with np.errstate(under="ignore"):
        out[:, 8] = (w * F(1e-20)) * F(1e-19)
    out[:, 9] = (l + r) - w
    out[:, 10] = w / x
    oint = np.stack([np.rint(iin.astype(F) * F(0.5)).astype(np.int32), np.rint(w).astype(np.int32)], 1)
    return out, oint


def run_on_gpu(flags: int = 0):
    """The check's GPU results and NumPy's, for a given compile flag (0 = how every real kernel is built)."""
    w, l, r, x, iin = _cases()
    with open(SHADER) as fh:
        lib = _metal.Library(fh.read(), flags)
    k = lib.kernel("selfcheck_float")
    n = len(w)
    bin_ = _metal.Buffer.of(np.stack([w, l, r, x], 1))
    bii = _metal.Buffer.of(iin)
    bout = _metal.Buffer(n * 12 * 4)
    boi = _metal.Buffer(n * 2 * 4)
    cmd = _metal.Command()
    cmd.dispatch(k, [bin_, bii, bout, boi], (n,), (256,), args=np.uint32(n).tobytes())
    cmd.end()
    got = bout.array(F, n * 12).reshape(n, 12).copy()
    goti = boi.array(np.int32, n * 2).reshape(n, 2).copy()
    return (got, goti), expected(w, l, r, x, iin)


def compare(got, want) -> dict:
    (g, gi), (e, ei) = got, want
    gb, eb = g.view(np.uint32), e.view(np.uint32)
    counts = {}
    for j, name in enumerate(OPS):
        counts[name] = int(np.count_nonzero(gb[:, j] != eb[:, j]))
    counts["rint_ties"] = int(np.count_nonzero(gi[:, 0] != ei[:, 0]))
    counts["rint"] = int(np.count_nonzero(gi[:, 1] != ei[:, 1]))
    # denormal probe: which way the GPU went
    sub = (e[:, 8] != 0) & (np.abs(e[:, 8]) < np.finfo(F).tiny)
    flushed = int(np.count_nonzero(sub & (g[:, 8] == 0)))
    kept = int(np.count_nonzero(sub & (gb[:, 8] == eb[:, 8])))
    fails = {k: v for k, v in counts.items() if k != "denormal" and v}
    return {"ok": not fails, "cases": len(g), "differences": counts, "failed_ops": sorted(fails),
            "denormal_cases": int(np.count_nonzero(sub)), "denormals_flushed": flushed, "denormals_kept": kept}


def _cache_path():
    base = os.environ.get("EJ2KM_CACHE") or os.path.join(os.path.expanduser("~"), "Library", "Caches",
                                                         "exact-jpeg2000-metal")
    return os.path.join(base, f"selfcheck-v{CACHE_VERSION}.json")


_in_process = None


def run(use_cache: bool = True) -> dict:
    """The self-check report (from the cache when its key matches). Never raises for a GPU problem: the report
    says ok = False and why. With use_cache, a process asks the disk cache once and keeps the answer (the
    environment cannot change under a running process; an OS update restarts it)."""
    global _in_process
    path = _cache_path()
    if use_cache and _in_process is not None and _in_process[0] == path \
            and os.environ.get("EJ2KM_SELFCHECK") != "always":
        return dict(_in_process[1], cached=True)
    rep = _run(use_cache)
    if use_cache and not rep.get("transient"):
        _in_process = (path, rep)
    return rep


def _run(use_cache: bool) -> dict:
    if not _metal.available():
        return {"ok": False, "why": _metal.why_unavailable(), "cached": False}
    env = environment()
    key = _key(env)
    path = _cache_path()
    if use_cache and os.environ.get("EJ2KM_SELFCHECK") != "always":
        try:
            with open(path) as fh:
                c = json.load(fh)
            if c.get("key") == key:
                return dict(c["report"], cached=True)
        except (OSError, ValueError, KeyError):
            pass
    t0 = time.perf_counter()
    try:
        rep = compare(*run_on_gpu(0))
    except _metal.MetalError as e:
        # a GPU failure is not a finding about the arithmetic: lossy files go to OpenJPEG for now, and nothing is
        # kept, on disk or in this process, so the next lossy decode checks again
        return {"ok": False, "why": str(e), "environment": env, "key": key, "cached": False, "transient": True}
    rep["seconds"] = round(time.perf_counter() - t0, 3)
    rep["environment"] = env
    rep["key"] = key
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump({"key": key, "report": rep}, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass
    return dict(rep, cached=False)
