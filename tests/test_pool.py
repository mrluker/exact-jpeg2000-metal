"""Pooled buffers: reuse never changes a result.

The decoder keeps Tier-1's scratch and output and the wavelet's second buffer in per-thread pools, not zeroed
(_metal.scratch). Two things must hold, and these tests check them on files of different sizes, layouts and
codings (exact-gpu-jpeg2000's five self-check files and a 9/7 file with one resolution):
- no stage reads a byte this decode did not write: with EJ2KM_POISON=1 every pooled buffer is filled with 0xAA when
  it is handed out, and each file must still decode to the hash it has with fresh buffers;
- no buffer is reused while GPU work that uses it may run: a decode waits for its command buffer before it returns,
  and each thread has its own pool. Two threads decode the files in opposite orders many times (forcing reuse and
  regrowth of every pooled buffer, on every Tier-1 route) and every result must equal the single-threaded one.
Runs as a script or under pytest. (bench/validate.sh also runs the whole corpus gate with EJ2KM_POISON=1.)
"""
import base64
import hashlib
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exact_jpeg2000_metal import _decode, _metal, _selfcheck_data  # noqa: E402
from test_tiny import ICT_N1  # noqa: E402

FILES = [base64.b64decode(b) for _n, _c, _s, b in _selfcheck_data.CASES] + [ICT_N1]
ROUTES = [None, "wpb", "wpb8", "il", "shared"]


def h(img):
    m = hashlib.sha256()
    for c in img.components:
        m.update(repr(c.shape).encode())
        m.update(c.astype("<i4").tobytes())
    return m.hexdigest()


def reference():
    """Hashes with fresh, zeroed buffers: the pools emptied before every decode, no poisoning."""
    old = _metal.POISON
    _metal.POISON = False
    try:
        out = {}
        for i, d in enumerate(FILES):
            for r in ROUTES:
                _metal.release_scratch()
                out[(i, r)] = h(_decode.decode(d, route=r))
        return out
    finally:
        _metal.POISON = old


def test_poisoned_reuse_single_thread():
    ref = reference()
    old = _metal.POISON
    _metal.POISON = True
    try:
        for _ in range(3):
            for i, d in enumerate(FILES):
                for r in ROUTES:
                    assert h(_decode.decode(d, route=r)) == ref[(i, r)], (i, r)
    finally:
        _metal.POISON = old


def test_two_threads_reuse():
    ref = reference()
    bad = []
    old = _metal.POISON
    _metal.POISON = True

    def work(order):
        for _ in range(6):
            for i in order:
                for r in ROUTES:
                    try:
                        if h(_decode.decode(FILES[i], route=r)) != ref[(i, r)]:
                            bad.append((i, r, "different"))
                    except Exception as e:                    # noqa: BLE001
                        bad.append((i, r, repr(e)))
    try:
        n = len(FILES)
        ts = [threading.Thread(target=work, args=(list(range(n)),)),
              threading.Thread(target=work, args=(list(reversed(range(n))),))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        _metal.POISON = old
    assert not bad, bad[:5]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
