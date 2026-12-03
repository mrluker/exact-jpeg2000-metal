"""The OpenJPEG library check: the reference build ($EJ2K_OPENJPEG, OpenJPEG 2.5.4 with -ffp-contract=off) passes
it, and, when $EJ2K_OPENJPEG_DEFAULT names a build that fuses multiply-adds (Apple clang's default), that build fails
it and decode() refuses to use it unless EJ2K_ALLOW_NONREFERENCE_OPENJPEG=1. Each library is loaded in a process of
its own. Runs as a script or under pytest.
"""
import os
import subprocess
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
CODE = r'''
import sys, base64
sys.path.insert(0, sys.argv[1])
import exact_jpeg2000_metal as ej
from exact_jpeg2000_metal import _openjpeg, _probe_data
rep = _openjpeg.reference_check()
data = base64.b64decode(_probe_data.PROBES[0][2])
try:
    ej.decode(data, prefer="cpu")
    used = "used"
except _openjpeg.NotReference:
    used = "refused"
print(rep["ok"], len(rep["differ"]), used)
'''


def run(lib, allow=False):
    env = dict(os.environ, EJ2K_OPENJPEG=lib)
    env.pop("EJ2K_ALLOW_NONREFERENCE_OPENJPEG", None)
    if allow:
        env["EJ2K_ALLOW_NONREFERENCE_OPENJPEG"] = "1"
    out = subprocess.run([sys.executable, "-I", "-c", CODE, SRC], env=env, capture_output=True, text=True,
                         check=True).stdout.split()
    return out[0] == "True", int(out[1]), out[2]


def test_reference_build_passes():
    assert run(os.environ["EJ2K_OPENJPEG"]) == (True, 0, "used")


def test_default_build_is_refused():
    lib = os.environ.get("EJ2K_OPENJPEG_DEFAULT")
    if not lib:
        print("skipped: EJ2K_OPENJPEG_DEFAULT not set")
        return
    ok, differ, used = run(lib)
    assert not ok and differ == 3 and used == "refused", (ok, differ, used)
    assert run(lib, allow=True)[2] == "used"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
