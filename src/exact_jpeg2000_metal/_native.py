"""The native Tier-2 helper (ej2k_t2): the same code as the GPU t2_decode kernel (_t2_core.h), on the CPU.

Found next to this file, or at $EJ2K_T2 (a path); EJ2K_T2=off disables it (Tier-2 then runs on the GPU).
"""
from __future__ import annotations

import ctypes as C
import os
import sys
import threading

from . import _env

_lib = None
_tried = False
_lock = threading.Lock()


def load():
    global _lib, _tried
    with _lock:
        if _tried:
            return _lib
        _tried = True
        env = os.environ.get("EJ2K_T2")
        if env == "off":
            return None
        name = "ej2k_t2.dll" if sys.platform == "win32" else ("libej2k_t2.dylib" if sys.platform == "darwin"
                                                               else "libej2k_t2.so")
        path = env or os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        try:
            lib = C.CDLL(path)
            if lib.ej2k_t2_abi() != 3:
                return None
            lib.ej2k_t2_decode.restype = None
            lib.ej2k_t2_decode_mt.restype = None
            lib.ej2k_cb_sizes.restype = C.c_longlong
            lib.ej2k_t1_order.restype = C.c_int
            _lib = lib
        except (OSError, AttributeError):
            _lib = None
        return _lib


def ptr(a):
    return C.c_void_p(a.ctypes.data)


def t2_decode(ntiles, arrays, ints):
    """arrays: the numpy arrays in kernel order (None where an int goes); ints: dict position -> value."""
    lib = load()
    args = [C.c_int(ntiles)]
    for i, a in enumerate(arrays):
        if i in ints:
            v = ints[i]
            if isinstance(v, tuple):          # (value, 64): a 64-bit argument
                args.append(C.c_longlong(v[0]))
            else:
                args.append(C.c_int(v))
        else:
            args.append(ptr(a))
    nth = min(ntiles, T2_THREADS)
    if nth > 1:
        lib.ej2k_t2_decode_mt(C.c_int(nth), *args)
    else:
        lib.ej2k_t2_decode(*args)


def cb_sizes(ncb, segcap, cb_numsegs, seg_len, seg_passes):
    """Per code-block gathered bytes, their exclusive prefix sum and coding passes (int64 each), and the total."""
    import numpy as np
    cbb, dst, passes = (np.empty(ncb, np.int64) for _ in range(3))
    total = load().ej2k_cb_sizes(C.c_int(ncb), C.c_int(segcap), ptr(cb_numsegs), ptr(seg_len), ptr(seg_passes),
                                 ptr(cbb), ptr(dst), ptr(passes))
    return cbb, dst, passes, int(total)


def t1_order(cb_w, cb_h, nbps, passes):
    """numpy.lexsort((cb_h, cb_w, nbps, -passes)) as int32, by counting sorts; None when a key range is too wide."""
    import numpy as np
    n = len(passes)
    order = np.empty(n, np.int32)
    rc = load().ej2k_t1_order(C.c_int(n), ptr(cb_w), ptr(cb_h), ptr(nbps), ptr(passes), ptr(order))
    return order if rc == 0 else None


# Tiles of a multi-tile image decoded on this many CPU threads at most (EJ2K_T2_THREADS; 1 = one after another).
T2_THREADS = _env.num("EJ2K_T2_THREADS", os.cpu_count() or 1, int, 1)


def gather(ncb, cb_head, chunk_next, chunk_off, chunk_len, tiledata, cb_numsegs, segcap, seg_len, cb_dst, dst):
    lib = load()
    lib.ej2k_gather.restype = None
    lib.ej2k_gather(C.c_int(ncb), ptr(cb_head), ptr(chunk_next), ptr(chunk_off), ptr(chunk_len), ptr(tiledata),
                    ptr(cb_numsegs), C.c_int(segcap), ptr(seg_len), ptr(cb_dst), ptr(dst))
