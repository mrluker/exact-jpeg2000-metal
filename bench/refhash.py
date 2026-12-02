"""The identity hash shared by the survey (OpenJPEG) and the gate (GPU): the image box, the number of components,
and per component its size, precision, signedness, subsampling and offset, then every sample (int32 LE)."""
import hashlib

import numpy as np

VERSION = "ej2k-hash-v2"


def image_hash(box, comps, infos):
    """box: (x0, y0, x1, y1); comps: host arrays (h, w); infos: dicts with prec, sgnd, dx, dy, x0, y0."""
    h = hashlib.sha256()
    h.update(VERSION.encode())
    h.update(repr((tuple(int(v) for v in box), len(comps))).encode())
    for c, inf in zip(comps, infos, strict=True):
        c = np.asarray(c)
        h.update(repr((c.shape, int(inf["prec"]), int(inf["sgnd"]), int(inf["dx"]), int(inf["dy"]),
                       int(inf["x0"]), int(inf["y0"]))).encode())
        h.update(np.ascontiguousarray(c, dtype="<i4").tobytes())
    return h.hexdigest()


def ref_hash(im):
    """For an _openjpeg.RefImage."""
    return image_hash((im.x0, im.y0, im.x1, im.y1), im.comps, im.info)


def gpu_hash(img):
    """For a _decode.Image (NumPy components over shared memory)."""
    return image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)
