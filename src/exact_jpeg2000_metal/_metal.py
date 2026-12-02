"""The Metal bridge (libej2km_metal.dylib, native/ej2km_metal.mm) through ctypes.

Found next to this file, or at $EJ2KM_METAL (a path). Buffers live in memory shared by the CPU and the GPU: each is
also a NumPy array over the same bytes, so nothing is copied between them. Every library is compiled with
one IEEE rounding per float add or multiply (the bridge adds the pragma and the math mode; see the .mm file).
"""
from __future__ import annotations

import ctypes as C
import json
import os
import threading

import numpy as np

ABI = 2
COMPILE_NO_PRAGMA = 1    # self-check negative tests only
COMPILE_FAST_MATH = 2    # ditto

_lib = None
_tried = False
_why = ""
_lock = threading.Lock()


class MetalError(RuntimeError):
    pass


def _load():
    global _lib, _tried, _why
    with _lock:
        if _tried:
            return _lib
        _tried = True
        path = os.environ.get("EJ2KM_METAL") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "libej2km_metal.dylib")
        try:
            lib = C.CDLL(path)
        except OSError as e:
            _why = f"bridge not loaded ({e.__class__.__name__})"
            return None
        if lib.ejm_abi() != ABI:
            _why = "bridge ABI mismatch"
            return None
        vp, cp, ip, ll = C.c_void_p, C.c_char_p, C.c_int, C.c_longlong
        lib.ejm_init.restype = ip
        lib.ejm_device_info.argtypes = [cp, ip]
        lib.ejm_compile.restype = vp
        lib.ejm_compile.argtypes = [cp, ip, cp, ip]
        lib.ejm_pipeline.restype = vp
        lib.ejm_pipeline.argtypes = [vp, cp, cp, ip]
        lib.ejm_pipeline_info.argtypes = [vp, C.POINTER(ip), C.POINTER(ip), C.POINTER(ip)]
        lib.ejm_buffer.restype = vp
        lib.ejm_buffer.argtypes = [ll, ip, C.POINTER(vp)]
        lib.ejm_release.argtypes = [vp]
        lib.ejm_cmd_begin.restype = vp
        lib.ejm_cmd_dispatch.argtypes = [vp, vp, ip, C.POINTER(vp), C.POINTER(ll), ip, vp, ll, ll, ll, ip, ip, ip,
                                         ip, ip]
        lib.ejm_cmd_end.argtypes = [vp, C.POINTER(C.c_double), cp, ip]
        if lib.ejm_init() != 0:
            _why = "no Metal device"
            return None
        _lib = lib
        return _lib


def available() -> bool:
    return _load() is not None


def why_unavailable() -> str:
    _load()
    return _why


def device_info() -> dict:
    lib = _load()
    if lib is None:
        raise MetalError(_why)
    buf = C.create_string_buffer(4096)
    if lib.ejm_device_info(buf, len(buf)) < 0:
        raise MetalError("device info failed")
    return json.loads(buf.value.decode())


class _Handle:
    __slots__ = ("ptr",)

    def __init__(self, ptr):
        self.ptr = ptr

    def __del__(self):
        p = getattr(self, "ptr", None)
        self.ptr = None
        if p and _lib is not None:
            _lib.ejm_release(p)


class Library(_Handle):
    """Compiled MSL. Pipelines are made once per function name and kept."""

    def __init__(self, source: str, flags: int = 0):
        lib = _load()
        if lib is None:
            raise MetalError(_why)
        err = C.create_string_buffer(8192)
        p = lib.ejm_compile(source.encode(), flags, err, len(err))
        if not p:
            raise MetalError("Metal compile failed: " + err.value.decode(errors="replace"))
        super().__init__(p)
        self._pipes = {}
        self._plock = threading.Lock()

    def kernel(self, name: str) -> "Kernel":
        with self._plock:
            k = self._pipes.get(name)
            if k is None:
                err = C.create_string_buffer(8192)
                p = _lib.ejm_pipeline(self.ptr, name.encode(), err, len(err))
                if not p:
                    raise MetalError(f"pipeline {name}: " + err.value.decode(errors="replace"))
                k = self._pipes[name] = Kernel(p, self)
            return k


class Kernel(_Handle):
    __slots__ = ("lib", "max_threads", "simd_width", "static_tg_memory")

    def __init__(self, ptr, lib):
        super().__init__(ptr)
        self.lib = lib            # keeps the library alive
        a, b, c = C.c_int(), C.c_int(), C.c_int()
        _lib.ejm_pipeline_info(ptr, C.byref(a), C.byref(b), C.byref(c))
        self.max_threads, self.simd_width, self.static_tg_memory = a.value, b.value, c.value


class Buffer(_Handle):
    """Shared memory; .array(dtype, count) is a NumPy view of its bytes (no copy)."""
    __slots__ = ("nbytes", "_addr", "__weakref__")

    def __init__(self, nbytes: int, zero: bool = True):
        lib = _load()
        if lib is None:
            raise MetalError(_why)
        addr = C.c_void_p()
        p = lib.ejm_buffer(int(nbytes), 1 if zero else 0, C.byref(addr))
        if not p:
            raise MetalError(f"buffer of {nbytes} bytes not allocated")
        super().__init__(p)
        self.nbytes = int(nbytes)
        self._addr = addr.value

    def array(self, dtype, count=None, offset=0) -> np.ndarray:
        dt = np.dtype(dtype)
        if count is None:
            count = (self.nbytes - offset) // dt.itemsize
        if offset < 0 or offset + count * dt.itemsize > max(self.nbytes, 16):
            raise ValueError("view outside the buffer")
        # the view's base holds this Buffer, so the memory outlives every array over it
        return np.asarray(_View(self, self._addr + offset, count * dt.itemsize)).view(dt)

    @classmethod
    def of(cls, arr: np.ndarray) -> "Buffer":
        arr = np.ascontiguousarray(arr)
        b = cls(arr.nbytes)
        b.array(np.uint8, arr.nbytes)[:] = arr.view(np.uint8).reshape(-1)
        return b


_pools = threading.local()


def scratch(tag: str, nbytes: int) -> Buffer:
    """A buffer of at least nbytes, not zeroed, kept per thread and per tag and reused by the next decode on this
    thread (decodes on other threads have their own). Only for memory every reader writes before it reads."""
    pool = getattr(_pools, "d", None)
    if pool is None:
        pool = _pools.d = {}
    b = pool.get(tag)
    if b is None or b.nbytes < nbytes:
        b = pool[tag] = Buffer(max(int(nbytes), 16), zero=False)
    if POISON:                      # tests: stale bytes are 0xAA, so a stage that reads one it did not write shows
        b.array(np.uint8)[:] = 0xAA
    return b


# EJ2KM_POISON=1: every pooled buffer is filled with 0xAA when it is handed out (bench/validate.sh runs a gate so)
POISON = os.environ.get("EJ2KM_POISON") == "1"


def release_scratch():
    """Drop this thread's pooled buffers."""
    _pools.d = {}


class _View:
    __slots__ = ("buf", "__array_interface__")

    def __init__(self, buf, addr, nbytes):
        self.buf = buf
        self.__array_interface__ = {"data": (addr, False), "shape": (nbytes,), "typestr": "|u1", "version": 3}


class Command:
    """Kernels encoded in order into one command buffer; end() commits, waits and returns the GPU time in ms."""

    def __init__(self):
        lib = _load()
        if lib is None:
            raise MetalError(_why)
        self._p = lib.ejm_cmd_begin()
        if not self._p:
            raise MetalError("no command buffer")
        self._keep = []

    def dispatch(self, kernel: Kernel, buffers, grid, group, args: bytes = b"", by_groups=False, tg_memory=0,
                 offsets=None):
        n = len(buffers)
        bufs = (C.c_void_p * max(n, 1))(*[b.ptr for b in buffers])
        offs = (C.c_longlong * max(n, 1))(*(offsets or [0] * n))
        g = tuple(grid) + (1,) * (3 - len(grid))
        t = tuple(group) + (1,) * (3 - len(group))
        a = C.create_string_buffer(args, len(args)) if args else None
        self._keep += [kernel, *buffers]
        rc = _lib.ejm_cmd_dispatch(self._p, kernel.ptr, n, bufs, offs, len(args), C.cast(a, C.c_void_p) if a else None,
                                   g[0], g[1], g[2], t[0], t[1], t[2], 1 if by_groups else 0, int(tg_memory))
        if rc:
            raise MetalError("dispatch failed")

    def end(self) -> float:
        ms = C.c_double()
        err = C.create_string_buffer(4096)
        p, self._p = self._p, None
        rc = _lib.ejm_cmd_end(p, C.byref(ms), err, len(err))
        self._keep = []
        if rc:
            raise MetalError("GPU work failed: " + err.value.decode(errors="replace"))
        return ms.value
