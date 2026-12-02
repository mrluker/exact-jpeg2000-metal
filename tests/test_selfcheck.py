"""The arithmetic self-check passes with the build every kernel uses, and fails for each build that would fuse or
reorder float operations (so the check can see the difference). Runs as a script or under pytest."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from exact_jpeg2000_metal import _metal, _selfcheck  # noqa: E402


def test_passes_as_built():
    rep = _selfcheck.compare(*_selfcheck.run_on_gpu(0))
    assert rep["ok"], rep
    assert rep["denormal_cases"] > 0


def test_catches_contraction_and_fast_math():
    for flags in (_metal.COMPILE_NO_PRAGMA, _metal.COMPILE_FAST_MATH, _metal.COMPILE_NO_PRAGMA | _metal.COMPILE_FAST_MATH):
        rep = _selfcheck.compare(*_selfcheck.run_on_gpu(flags))
        assert not rep["ok"], (flags, rep)


def test_cache_key_and_reuse():
    with tempfile.TemporaryDirectory() as d:
        os.environ["EJ2KM_CACHE"] = d
        try:
            a = _selfcheck.run()
            b = _selfcheck.run()
        finally:
            del os.environ["EJ2KM_CACHE"]
        assert a["ok"] and not a["cached"]
        assert b["ok"] and b["cached"] and b["key"] == a["key"]
        env = _selfcheck.environment()
        for k in ("macos_build", "gpu", "apple_family", "metal_framework", "mtl_compiler", "check_source"):
            assert k in env, k
        changed = dict(env, macos_build=env["macos_build"] + "x")
        assert _selfcheck._key(changed) != a["key"]


def test_buffer_views_share_memory():
    import numpy as np
    b = _metal.Buffer(64)
    v = b.array(np.int32)
    v[:] = np.arange(16)
    del b                       # the view keeps the buffer alive
    assert int(v.sum()) == 120


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
