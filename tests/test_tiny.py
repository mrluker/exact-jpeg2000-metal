"""The denormal guard (E_TINY) acts: tiny 9/7 values decline the file wherever they arise.

Apple GPUs flush denormal float results to zero; OpenJPEG on the CPU keeps them. Every 9/7 and ICT float result,
the dequantised coefficients included, is checked on the GPU, and one that is not zero and below 2^-90 declines the
file (shaders/dwt.metal explains why no denormal can arise before that). Real files never come near (no gate file
does: a step size is at least 2^-30), so the tests push tiny values into a real decode through test hooks:

- the step sizes scaled by 2^-100 before Tier-1: Tier-1's dequantisation check fires;
- a tiny value written into Tier-1's output of a 9/7 file with five resolutions: the wavelet check fires;
- the same into a 9/7 ICT file with one resolution (no wavelet): the ICT check fires;
- controls: values of 2^-80 (above the bound) and unchanged files are not declined.

Data: exact-gpu-jpeg2000's self-check file rgb8_lossy_97_ict (180 x 120, 9/7, ICT, 5 resolutions), and ICT_N1
below: a 24 x 16 synthetic RGB pattern (r = 10x mod 256, g = 15y mod 256, b = 7(x + y) mod 256) encoded by
OpenJPEG 2.5.4's opj_compress (built with -ffp-contract=off) with -n 1 -I -r 10 (9/7, ICT, one resolution).
Runs as a script or under pytest.
"""
import base64
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from exact_jpeg2000_metal import _decode, _host, _selfcheck_data  # noqa: E402

ICT_N1 = base64.b64decode("/0//UQAvAAAAAAAYAAAAEAAAAAAAAAAAAAAAGAAAABAAAAAAAAAAAAADBwEBBwEBBwEB/1IADAAAAAEBAAQEAAD/XAAFQkAA/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS40/5AACgAAAAAAIgAB/5PdQBI4KCdieico+22kQnif386AgP/Z")
RGB97 = next(base64.b64decode(b) for name, _n, _s, b in _selfcheck_data.CASES if name == "rgb8_lossy_97_ict")
TINY = "below 2^-90"


def declined(data, **hooks):
    try:
        _decode.decode(data, **hooks)
        return None
    except _host.GpuDeclined as e:
        return str(e)


def put(value):
    """An _after_t1 hook: the float value into the first coefficient of every tile component."""
    def hook(prep, out):
        a = out.array(np.float32)
        for off in prep.g.tc["offset"]:
            a[int(off)] = np.float32(value)
    return hook


def test_files_decode_unchanged():
    for data in (RGB97, ICT_N1):
        assert declined(data) is None


def test_dequantisation_check():
    def scale(prep, t2):
        prep.halfstep = (prep.halfstep.astype(np.float64) * 2.0 ** -100).astype(np.float32)
    for route in ("shared", "wpb", "wpb8", "il"):
        why = declined(RGB97, route=route, _before_t1=scale)
        assert why is not None and TINY in why, (route, why)


def test_wavelet_check():
    why = declined(RGB97, _after_t1=put(2.0 ** -100))
    assert why is not None and TINY in why, why
    assert declined(RGB97, _after_t1=put(2.0 ** -80)) is None


def test_ict_check():
    numres = {int(n) for n in _host.prepare(ICT_N1).g.tc["numres"]}
    assert numres == {1}, numres                     # no wavelet: only the ICT can see the value
    why = declined(ICT_N1, _after_t1=put(2.0 ** -100))
    assert why is not None and TINY in why, why
    assert declined(ICT_N1, _after_t1=put(2.0 ** -80)) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
