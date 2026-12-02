"""exact-jpeg2000-metal: JPEG 2000 decoding on Apple GPUs (Metal) with the samples of OpenJPEG 2.5.4 built without
floating-point contraction (-ffp-contract=off, or MSVC / x86-64 without FMA). Work in progress: step 1 (the Metal
bridge and the arithmetic self-check)."""
from __future__ import annotations

__version__ = "0.0.1"
__all__ = ["self_check", "device_report"]


def self_check(use_cache: bool = True) -> dict:
    """Does this GPU compute OpenJPEG's float expressions bit for bit? Cached per macOS build, GPU and Metal
    compiler; see _selfcheck.py."""
    from . import _selfcheck
    return _selfcheck.run(use_cache)


def device_report() -> dict:
    from . import _metal, _selfcheck
    rep = {"metal": _metal.available()}
    if rep["metal"]:
        rep["device"] = _metal.device_info()
    else:
        rep["why"] = _metal.why_unavailable()
    rep["environment"] = _selfcheck.environment()
    return rep
