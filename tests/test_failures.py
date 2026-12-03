"""Failures inside decode() and decode_batch(): each is injected, and the result checked.

- a GPU failure (MetalError) in decode(), in decode_batch's GPU thread, Unsupported or any other error while
  decode_batch plans: the file comes back with OpenJPEG's samples, never a missing entry;
- the OpenJPEG library failing as a whole (NotReference: not the reference build; OSError: not found) in a CPU
  worker: decode_batch raises it, after every thread has stopped;
- a GPU failure during the self-check is not kept as the self-check's answer;
- EJ2K_OPENJPEG naming a library that does not load raises (no other library is used silently); a bad
  EJ2KM_GPU_MARGIN warns and keeps the default.
Data: the files of test_batch.py. Runs as a script or under pytest.
"""
import os
import subprocess
import sys
import tempfile
import threading
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _decode, _host, _metal, _openjpeg, _selfcheck  # noqa: E402
from exact_jpeg2000_metal._codestream import Unsupported  # noqa: E402
from test_batch import BASE, batch_files  # noqa: E402
from test_pool import h  # noqa: E402

VICTIM = BASE[3]
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")


class patched:
    """Replace obj.name with fn for the duration of a with block."""

    def __init__(self, obj, name, fn):
        self.obj, self.name, self.fn = obj, name, fn

    def __enter__(self):
        self.real = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.fn(self.real))

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.real)


def failing_for(victim, exc):
    """A wrapper that raises exc for the victim file's bytes (or for every call when victim is None)."""
    def wrap(real):
        def f(data, *a, **k):
            d = data if isinstance(data, (bytes, bytearray)) else getattr(data, "data", None)
            if victim is None or d == victim:
                raise exc
            return real(data, *a, **k)
        return f
    return wrap


def check_batch(out, datas):
    want = [h(ej.decode(d, prefer="cpu")) for d in datas]
    assert len(out) == len(datas)
    assert all(o is not None for o in out)
    for i, (img, w) in enumerate(zip(out, want)):
        assert h(img) == w, i


def test_decode_gpu_error_falls_back():
    with patched(_decode, "decode", failing_for(VICTIM, _metal.MetalError("test: command buffer failed"))):
        img = ej.decode(VICTIM, prefer="gpu")
    assert img.path == "cpu" and img.why.startswith("GPU error"), (img.path, img.why)
    assert h(img) == h(ej.decode(VICTIM, prefer="cpu"))


def test_batch_gpu_error_falls_back():
    datas = batch_files()
    with patched(_decode, "decode", failing_for(VICTIM, _metal.MetalError("test: command buffer failed"))):
        out = ej.decode_batch(datas, prefer="gpu", cpu_workers=3)
    check_batch(out, datas)
    assert all(o.path == "cpu" for o, d in zip(out, datas) if d is VICTIM)


def test_batch_planner_unsupported():
    datas = batch_files()
    # Unsupported from Tier-2 for every file (the planner must decline each, not stop)
    with patched(_host, "tier2", failing_for(None, Unsupported("test: Tier-2 refuses it"))):
        out = ej.decode_batch(datas, prefer="gpu", cpu_workers=3)
    check_batch(out, datas)
    assert all(o.path == "cpu" for o in out)


def test_batch_planner_other_error():
    datas = batch_files()
    calls = {"n": 0}
    lock = threading.Lock()

    def wrap(real):
        def f(data, prefer):
            with lock:
                calls["n"] += 1
                n = calls["n"]
            if n == 3:                                # the planner fails on its third file
                raise RuntimeError("test: planner bug")
            return real(data, prefer)
        return f
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with patched(ej, "_plan_header", wrap):
            out = ej.decode_batch(datas, prefer="gpu", cpu_workers=3)
    check_batch(out, datas)
    assert any(o.why.startswith("planning failed") for o in out)
    planning = [x for x in w if "planning failed" in str(x.message)]
    assert len(planning) == 1 and "test: planner bug" in str(planning[0].message), [str(x.message) for x in w]


def test_batch_library_failure_raises():
    datas = batch_files(2)
    for exc in (_openjpeg.NotReference("test: not the reference"), OSError("test: libopenjp2 not found")):
        with patched(ej, "_cpu", failing_for(None, exc)):
            try:
                ej.decode_batch(datas, prefer="cpu", cpu_workers=3)
            except type(exc) as e:
                assert e is exc
            else:
                raise AssertionError(f"{type(exc).__name__} was not raised")


def test_selfcheck_gpu_error_not_kept():
    with tempfile.TemporaryDirectory() as d:
        old = os.environ.get("EJ2KM_CACHE")
        os.environ["EJ2KM_CACHE"] = d
        saved = _selfcheck._in_process
        _selfcheck._in_process = None
        try:
            def boom(real):
                def f(*a, **k):
                    raise _metal.MetalError("test: GPU lost")
                return f
            with patched(_selfcheck, "run_on_gpu", boom):
                rep = _selfcheck.run()
            assert rep["ok"] is False and rep.get("transient"), rep
            assert _selfcheck._in_process is None                 # not kept in this process
            assert not os.listdir(d)                              # nor on disk
            assert _selfcheck.run()["ok"] is True                 # the next call checks again
        finally:
            _selfcheck._in_process = saved
            if old is None:
                os.environ.pop("EJ2KM_CACHE", None)
            else:
                os.environ["EJ2KM_CACHE"] = old


def huge_header(data):
    """data's codestream with the SIZ width raised so OpenJPEG's image would need about 200 GB (a fuzz case,
    seed 289 case 8542, did this; OpenJPEG 2.5.4 then allocates it and macOS ends the process)."""
    o = data.find(b"\xff\x4f\xff\x51")
    b = bytearray(data)
    b[o + 8:o + 12] = (536871040).to_bytes(4, "big")       # Xsiz
    b[o + 24:o + 28] = (262272).to_bytes(4, "big")         # XTsiz, so the tile count stays small
    return bytes(b)


def test_huge_image_refused():
    """decode() and decode_batch() refuse it with DecodeError, without calling OpenJPEG (which would end the
    process), whichever side was asked for."""
    bad = huge_header(BASE[0])
    for prefer in ("cpu", "gpu", "auto"):
        try:
            ej.decode(bad, prefer=prefer)
        except ej.DecodeError as e:
            assert "EJ2K_MAX_IMAGE_BYTES" in str(e), str(e)
        else:
            raise AssertionError(f"prefer={prefer}: not refused")
    out = ej.decode_batch([BASE[1], bad, BASE[1]], prefer="gpu", cpu_workers=2)
    assert isinstance(out[1], ej.DecodeError), out[1]
    assert h(out[0]) == h(out[2]) == h(ej.decode(BASE[1], prefer="cpu"))


def test_copy_matches_old_cast():
    """Copying a component straight into its output type equals the int32 copy followed by astype it replaced,
    for extreme values, signed and unsigned."""
    import ctypes
    import numpy as np
    v = np.array([-2**31, -2**31 + 1, -65537, -65536, -32769, -32768, -257, -256, -129, -128, -1, 0, 1, 127, 128,
                  255, 256, 32767, 32768, 65535, 65536, 2**31 - 1], dtype=np.int32).reshape(2, 11)
    ptr = v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    for dt in (np.uint8, np.int8, np.uint16, np.int16, np.int32):
        new = _openjpeg._copy_component(ptr, 2, 11, np.dtype(dt))
        old = v.copy().astype(dt, copy=False)
        assert new.dtype == old.dtype and new.tobytes() == old.tobytes(), dt


def test_copy_failure_midway():
    """A failure while copying component 1 of 3: DecodeError, the components already copied are freed once and the
    rest by opj_image_destroy (no double free), and the library keeps working."""
    rgb = BASE[0]
    want = h(ej.decode(rgb, prefer="cpu"))
    calls = {"n": 0}

    def wrap(real):
        def f(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise MemoryError("test: injected after component 0")
            return real(*a, **k)
        return f
    with patched(_openjpeg, "_copy_component", wrap):
        try:
            ej.decode(rgb, prefer="cpu")
        except ej.DecodeError as e:
            assert "ran out of memory copying component 1" in str(e), str(e)
        else:
            raise AssertionError("not raised")
    assert h(ej.decode(rgb, prefer="cpu")) == want
    out = ej.decode_batch([rgb, rgb], prefer="cpu", cpu_workers=2)
    assert all(h(o) == want for o in out)


def test_copy_failure_midway_malloc_checks():
    """The same under the macOS allocator's scribble and guard-edge checks, in a child process."""
    r = _child("import sys; sys.path.insert(0, " + repr(os.path.dirname(os.path.abspath(__file__))) + ")\n"
               "import test_failures as t\nt.test_copy_failure_midway()\nprint('child ok')\n",
               {"MallocScribble": "1", "MallocGuardEdges": "1",
                "EJ2K_OPENJPEG": os.environ.get("EJ2K_OPENJPEG", "")})
    assert r.returncode == 0 and "child ok" in r.stdout, (r.returncode, r.stdout[-500:], r.stderr[-1500:])


def _child(code, env):
    e = dict(os.environ, **env)
    e.pop("EJ2K_ALLOW_NONREFERENCE_OPENJPEG", None)
    return subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {SRC!r}); " + code],
                          env=e, capture_output=True, text=True)


def test_bad_openjpeg_path_raises():
    r = _child("import exact_jpeg2000_metal as ej\n"
               "try:\n    ej.decode(b'x', prefer='cpu')\nexcept OSError as err:\n    print('OSError', err)\n",
               {"EJ2K_OPENJPEG": "/nonexistent/libopenjp2.7.dylib"})
    assert "OSError EJ2K_OPENJPEG=" in r.stdout, (r.stdout, r.stderr)


def test_bad_margin_warns():
    r = _child("import warnings; warnings.simplefilter('always')\nimport exact_jpeg2000_metal as ej\n"
               "print('margin', ej.GPU_MARGIN)", {"EJ2KM_GPU_MARGIN": "abc"})
    assert r.returncode == 0 and "margin 1.0" in r.stdout and "EJ2KM_GPU_MARGIN" in r.stderr, (r.stdout, r.stderr)


if __name__ == "__main__":
    warnings.simplefilter("default")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
