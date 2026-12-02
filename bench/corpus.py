"""The local test corpus: every JPEG 2000 file under the data root, grouped by set.

The data root is $EJ2K_DATA (default: the folder `data` next to `bench`, which bench/fetch_datasets.py fills). No
image is in the repository; bench/sources.json and docs/DATASETS.md record where each set came from.
"""
import os

ROOT = os.environ.get("EJ2K_DATA") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

SETS = {
    "conformance": "openjpeg-data/openjpeg-data-39524bd3a601d90ed8e0177559400d23945f96a9/input/conformance",
    "nonregression": "openjpeg-data/openjpeg-data-39524bd3a601d90ed8e0177559400d23945f96a9/input/nonregression",
    "medical": "nema-j2k",
    "satellite": "sentinel2",
    "generated": "generated",
}

SIGS = (b"\x00\x00\x00\x0cjP  \r\n\x87\n", b"\xff\x4f\xff\x51")


def is_j2k(path):
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return head.startswith(SIGS[0]) or head.startswith(SIGS[1])


def files(sets=None):
    """Yield (set name, path) for every JPEG 2000 file (by signature) in the chosen sets."""
    for name, rel in SETS.items():
        if sets and name not in sets:
            continue
        d = os.path.join(ROOT, rel)
        if not os.path.isdir(d):
            continue
        for root, _, fs in os.walk(d):
            for f in sorted(fs):
                p = os.path.join(root, f).replace("\\", "/")
                if is_j2k(p):
                    yield name, p
