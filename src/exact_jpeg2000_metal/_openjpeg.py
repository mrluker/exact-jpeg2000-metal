"""The CPU reference: OpenJPEG's libopenjp2, called through ctypes.

Every GPU result is defined as equal to what this module returns: the decoded component samples of
``opj_decode`` (``opj_image_t.comps[i].data``, int32 per sample) with OpenJPEG's default decoder
parameters, as MuPDF and ``opj_decompress`` call it (no reduce, all layers, OpenJPEG's default strict
mode: a truncated or damaged code-block stream is an error, not a partial decode).

The library is found from, in order: the ``EJ2K_OPENJPEG`` environment variable (a path to the
shared library), a copy next to this file, then the system's search path.
"""
from __future__ import annotations

import ctypes as C
import os
import sys
import threading
import warnings
from dataclasses import dataclass, field

import numpy as np

REFERENCE_VERSION = "2.5.4"     # the OpenJPEG release the GPU path reproduces
OPJ_CODEC_J2K = 0
OPJ_CODEC_JP2 = 2

_JP2_SIG = b"\x00\x00\x00\x0cjP  \r\n\x87\n"
_J2K_SIG = b"\xff\x4f\xff\x51"


class _ImageComp(C.Structure):
    _fields_ = [("dx", C.c_uint32), ("dy", C.c_uint32), ("w", C.c_uint32), ("h", C.c_uint32),
                ("x0", C.c_uint32), ("y0", C.c_uint32), ("prec", C.c_uint32), ("bpp", C.c_uint32),
                ("sgnd", C.c_uint32), ("resno_decoded", C.c_uint32), ("factor", C.c_uint32),
                ("data", C.POINTER(C.c_int32)), ("alpha", C.c_uint16)]


class _Image(C.Structure):
    _fields_ = [("x0", C.c_uint32), ("y0", C.c_uint32), ("x1", C.c_uint32), ("y1", C.c_uint32),
                ("numcomps", C.c_uint32), ("color_space", C.c_int), ("comps", C.POINTER(_ImageComp)),
                ("icc_profile_buf", C.c_void_p), ("icc_profile_len", C.c_uint32)]


_MSG_CB = C.CFUNCTYPE(None, C.c_char_p, C.c_void_p)
_READ_CB = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p)
_SKIP_CB = C.CFUNCTYPE(C.c_int64, C.c_int64, C.c_void_p)
_SEEK_CB = C.CFUNCTYPE(C.c_int, C.c_int64, C.c_void_p)

_lib = None
_lib_path = None
_lib_lock = threading.Lock()


def _candidates():
    env = os.environ.get("EJ2K_OPENJPEG")
    if env:
        yield env
    here = os.path.dirname(os.path.abspath(__file__))
    names = ["openjp2.dll"] if sys.platform == "win32" else (
        ["libopenjp2.dylib", "libopenjp2.7.dylib"] if sys.platform == "darwin" else ["libopenjp2.so.7", "libopenjp2.so"])
    for n in names:
        p = os.path.join(here, n)
        if os.path.exists(p):
            yield p
    yield from names


def load(path: str | None = None):
    """Load libopenjp2 (once) and return the ctypes handle."""
    global _lib, _lib_path
    with _lib_lock:
        if _lib is not None and path is None:
            return _lib
        err = None
        env = os.environ.get("EJ2K_OPENJPEG")
        for cand in ([path] if path else _candidates()):
            try:
                lib = C.CDLL(cand)
                break
            except OSError as e:
                if not path and env and cand == env:     # the library asked for by name: never another silently
                    raise OSError(f"EJ2K_OPENJPEG={env!r} could not be loaded: {e}") from e
                err = e
        else:
            raise OSError(f"libopenjp2 not found (set EJ2K_OPENJPEG to its path): {err}")
        lib.opj_version.restype = C.c_char_p
        lib.opj_create_decompress.restype = C.c_void_p
        lib.opj_create_decompress.argtypes = [C.c_int]
        lib.opj_set_default_decoder_parameters.argtypes = [C.c_void_p]
        lib.opj_setup_decoder.argtypes = [C.c_void_p, C.c_void_p]
        lib.opj_setup_decoder.restype = C.c_int
        lib.opj_codec_set_threads.argtypes = [C.c_void_p, C.c_int]
        lib.opj_codec_set_threads.restype = C.c_int
        for f in ("opj_set_error_handler", "opj_set_warning_handler", "opj_set_info_handler"):
            getattr(lib, f).argtypes = [C.c_void_p, _MSG_CB, C.c_void_p]
            getattr(lib, f).restype = C.c_int
        lib.opj_stream_create.restype = C.c_void_p
        lib.opj_stream_create.argtypes = [C.c_size_t, C.c_int]
        lib.opj_stream_set_read_function.argtypes = [C.c_void_p, _READ_CB]
        lib.opj_stream_set_skip_function.argtypes = [C.c_void_p, _SKIP_CB]
        lib.opj_stream_set_seek_function.argtypes = [C.c_void_p, _SEEK_CB]
        lib.opj_stream_set_user_data.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        lib.opj_stream_set_user_data_length.argtypes = [C.c_void_p, C.c_uint64]
        lib.opj_read_header.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.POINTER(_Image))]
        lib.opj_read_header.restype = C.c_int
        lib.opj_decode.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(_Image)]
        lib.opj_decode.restype = C.c_int
        lib.opj_end_decompress.argtypes = [C.c_void_p, C.c_void_p]
        lib.opj_end_decompress.restype = C.c_int
        lib.opj_image_destroy.argtypes = [C.POINTER(_Image)]
        lib.opj_image_data_free.argtypes = [C.c_void_p]
        lib.opj_image_data_free.restype = None
        lib.opj_stream_destroy.argtypes = [C.c_void_p]
        lib.opj_destroy_codec.argtypes = [C.c_void_p]
        lib.opj_has_thread_support.restype = C.c_int
        _lib, _lib_path = lib, getattr(lib, "_name", path)
        v = lib.opj_version().decode()
        if v != REFERENCE_VERSION:
            warnings.warn(f"libopenjp2 {v} loaded from {_lib_path}; the GPU path reproduces OpenJPEG "
                          f"{REFERENCE_VERSION}, so the CPU route may give other samples on some files "
                          f"(set EJ2K_OPENJPEG to a {REFERENCE_VERSION} build)", RuntimeWarning, stacklevel=3)
        return lib


class NotReference(RuntimeError):
    """The loaded libopenjp2 does not decode like the reference build (OpenJPEG 2.5.4, -ffp-contract=off)."""


_ref_check = {}


def reference_check() -> dict:
    """Does the loaded libopenjp2 decode like the reference build? Decodes three small lossy files (_probe_data:
    Apple clang's default build, which fuses multiply-adds, gives other samples on each) and compares their hashes
    with the reference's. Cached per library."""
    import hashlib
    import base64
    from ._probe_data import PROBES
    load()
    if _lib_path in _ref_check:
        return _ref_check[_lib_path]
    bad = []
    for name, want, b64 in PROBES:
        try:
            r = decode(base64.b64decode(b64), threads=1)
        except OpenJPEGError as e:
            bad.append(f"{name}: {e}")
            continue
        m = hashlib.sha256(repr((r.x0, r.y0, r.x1, r.y1, len(r.comps))).encode())
        for c in r.comps:
            m.update(c.astype("<i4").tobytes())
        if m.hexdigest() != want:
            bad.append(name)
    rep = {"ok": not bad and version() == REFERENCE_VERSION, "version": version(), "probes": len(PROBES),
           "differ": bad}
    _ref_check[_lib_path] = rep
    return rep


def require_reference():
    """Raise NotReference unless the loaded libopenjp2 passes reference_check() (or
    EJ2K_ALLOW_NONREFERENCE_OPENJPEG=1 is set: then its samples are used as they are)."""
    if os.environ.get("EJ2K_ALLOW_NONREFERENCE_OPENJPEG") == "1":
        return
    rep = reference_check()
    if not rep["ok"]:
        raise NotReference(
            f"libopenjp2 {rep['version']} does not decode like OpenJPEG {REFERENCE_VERSION} built with "
            f"-ffp-contract=off (probes differing: {rep['differ'] or 'none, but the version differs'}). A build "
            f"that fuses multiply-adds (Apple clang's default) gives other lossy samples. Build the "
            f"reference with tools/openjpeg/build.sh <openjpeg-2.5.4 source> <out> -ffp-contract=off and set "
            f"EJ2K_OPENJPEG to its libopenjp2.7.dylib, or set EJ2K_ALLOW_NONREFERENCE_OPENJPEG=1 to accept "
            f"that library's samples.")


def version() -> str:
    return load().opj_version().decode()


def library_path() -> str | None:
    load()
    return _lib_path


@dataclass
class RefImage:
    """What opj_decode returned: one entry per component."""
    x0: int
    y0: int
    x1: int
    y1: int
    color_space: int
    comps: list            # list of numpy int32 arrays (h, w)
    info: list             # per component dict: dx, dy, x0, y0, prec, sgnd, alpha
    warnings: list = field(default_factory=list)
    icc_profile: bytes | None = None


class OpenJPEGError(RuntimeError):
    def __init__(self, msg, errors=(), warnings=()):
        super().__init__(msg)
        self.errors = list(errors)
        self.warnings = list(warnings)


SILENT = "OpenJPEG refused the file without a message"


def codec_of(data: bytes) -> int:
    if data[:12] == _JP2_SIG:
        return OPJ_CODEC_JP2
    if data[:4] == _J2K_SIG:
        return OPJ_CODEC_J2K
    raise ValueError("not a JPEG 2000 file (neither a JP2 signature box nor an SOC+SIZ codestream)")


def _copy_component(ptr, h, w, dt):
    """One OpenJPEG component (int32) as a new array of dtype dt: NumPy's astype, the same cast as the int32 copy
    followed by astype that this replaced (a value out of dt's range would wrap as that cast does). A codestream
    component's values fit the narrow type of its precision; a JP2 palette channel's need not (a signed channel's
    entries are read unsigned), so __init__._guard asks for int32 for every component of such a file."""
    return np.ctypeslib.as_array(ptr, shape=(h, w)).astype(dt, copy=True)


def decode(data: bytes, threads: int = 1, dtypes=None) -> RefImage:
    """Decode with OpenJPEG. ``threads`` is passed to opj_codec_set_threads (1 = MuPDF's setting).

    Components are copied out one at a time, and each component's OpenJPEG buffer is freed as soon as it is copied, so
    there is no int32 copy of the whole image (on macOS the freed buffers can stay in the footprint: the peak is then
    OpenJPEG's image plus every copy, which _alloc counts). ``dtypes`` (a function of the
    components' precisions and signedness, returning one NumPy dtype per component; default int32) copies straight into
    the output type, with no int32 copy in between. The values are OpenJPEG's either way."""
    lib = load()
    data = bytes(data)
    try:
        codec_fmt = codec_of(data)
    except ValueError as e:
        raise OpenJPEGError(str(e)) from None
    errors, warnings = [], []

    def on_err(msg, _):
        errors.append(msg.decode(errors="replace").rstrip())

    def on_warn(msg, _):
        warnings.append(msg.decode(errors="replace").rstrip())

    def on_info(msg, _):
        pass

    cb_err, cb_warn, cb_info = _MSG_CB(on_err), _MSG_CB(on_warn), _MSG_CB(on_info)
    pos = [0]
    n = len(data)
    buf = C.create_string_buffer(data, n)

    def rd(dst, size, _):
        p = pos[0]
        if p >= n:
            return C.c_size_t(-1).value
        k = min(size, n - p)
        C.memmove(dst, C.addressof(buf) + p, k)
        pos[0] = p + k
        return k

    def sk(off, _):
        p = pos[0]
        q = min(max(p + off, 0), n)
        pos[0] = q
        return q - p

    def sek(off, _):
        if off < 0 or off > n:
            return 0
        pos[0] = off
        return 1

    cb_rd, cb_sk, cb_sek = _READ_CB(rd), _SKIP_CB(sk), _SEEK_CB(sek)
    params = C.create_string_buffer(65536)     # opj_dparameters_t is ~ 8.3 KB; generous
    lib.opj_set_default_decoder_parameters(params)
    codec = lib.opj_create_decompress(codec_fmt)
    stream = None
    img = C.POINTER(_Image)()
    try:
        lib.opj_set_error_handler(codec, cb_err, None)
        lib.opj_set_warning_handler(codec, cb_warn, None)
        lib.opj_set_info_handler(codec, cb_info, None)
        def failed(call):
            # an opj_* call that fails without an error message: in practice an allocation that failed, which the
            # memory limit should have refused first (fuzzing counts it as a finding, OPENJPEG-SILENT)
            if not errors:
                return OpenJPEGError(f"{SILENT} ({call} failed)", errors, warnings)
            return OpenJPEGError(f"{call} failed: " + "; ".join(errors), errors, warnings)
        if not lib.opj_setup_decoder(codec, params):
            raise failed("opj_setup_decoder")
        if threads != 1:
            lib.opj_codec_set_threads(codec, int(threads))
        stream = lib.opj_stream_create(1 << 20, 1)
        lib.opj_stream_set_read_function(stream, cb_rd)
        lib.opj_stream_set_skip_function(stream, cb_sk)
        lib.opj_stream_set_seek_function(stream, cb_sek)
        lib.opj_stream_set_user_data(stream, None, None)
        lib.opj_stream_set_user_data_length(stream, n)
        if not lib.opj_read_header(stream, codec, C.byref(img)):
            raise failed("opj_read_header")
        if not lib.opj_decode(codec, stream, img):
            raise failed("opj_decode")
        if not lib.opj_end_decompress(codec, stream):
            raise failed("opj_end_decompress")
        im = img.contents
        comps, info = [], []
        for i in range(im.numcomps):
            if not im.comps[i].data:
                raise OpenJPEGError(f"component {i} has no data", errors, warnings)
        dts = (dtypes([im.comps[i].prec for i in range(im.numcomps)], [im.comps[i].sgnd for i in range(im.numcomps)])
               if dtypes else [np.dtype(np.int32)] * im.numcomps)
        for i in range(im.numcomps):
            c = im.comps[i]
            try:
                a = _copy_component(c.data, c.h, c.w, dts[i])
            except MemoryError as e:               # ours, not OpenJPEG's: the finally below frees what is left, once
                raise OpenJPEGError(f"ran out of memory copying component {i} of OpenJPEG's output "
                                    f"({c.w} x {c.h} as {dts[i]}): {e}", errors, warnings) from None
            except Exception as e:                 # the finally below frees what is left, once
                raise OpenJPEGError(f"copying component {i} failed: {type(e).__name__}: {e}", errors, warnings) \
                    from None
            # free this component's buffer now and set it to NULL, so opj_image_destroy (which skips NULL data)
            # cannot free it again
            lib.opj_image_data_free(C.cast(c.data, C.c_void_p))
            im.comps[i].data = None
            comps.append(a)
            info.append(dict(dx=c.dx, dy=c.dy, x0=c.x0, y0=c.y0, w=c.w, h=c.h, prec=c.prec, sgnd=c.sgnd,
                             alpha=c.alpha, factor=c.factor, resno_decoded=c.resno_decoded))
        icc = C.string_at(im.icc_profile_buf, im.icc_profile_len) if im.icc_profile_buf and im.icc_profile_len else None
        return RefImage(im.x0, im.y0, im.x1, im.y1, im.color_space, comps, info, warnings, icc)
    finally:
        if img:
            lib.opj_image_destroy(img)
        if stream:
            lib.opj_stream_destroy(stream)
        lib.opj_destroy_codec(codec)
