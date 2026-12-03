"""decode_batch: results in input order; every file decoded exactly once; a file the GPU worker takes and then
declines goes to the CPU once, never twice.

The GPU path is made to decline one chosen file after the GPU worker has taken it (a stand-in for a kernel error
bit), and every call of the CPU decoder is counted per file. Data: exact-gpu-jpeg2000's five self-check files and
the one-resolution ICT file of test_tiny, repeated so the batch is long enough for both sides to take files.
Runs as a script or under pytest.
"""
import base64
import collections
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _decode, _host, _selfcheck_data  # noqa: E402
from test_pool import h  # noqa: E402
from test_tiny import ICT_N1  # noqa: E402

BASE = [base64.b64decode(b) for _n, _c, _s, b in _selfcheck_data.CASES] + [ICT_N1]


def batch_files(k=8):
    """Each base file k times (the same bytes objects: calls are counted per object below)."""
    return [BASE[i % len(BASE)] for i in range(k * len(BASE))]


def test_order_and_once():
    datas = batch_files()
    want = [h(ej.decode(d, prefer="cpu")) for d in datas]
    calls = collections.Counter()
    lock = threading.Lock()
    real_cpu, real_gpu = ej._cpu, _decode.decode
    victim = BASE[3]                              # the GPU path declines this file after taking it
    gpu_calls = collections.Counter()

    def counting_cpu(data, dtype, threads, why, guard=False):
        with lock:
            calls[(id(data), why.split(":")[0])] += 1
        return real_cpu(data, dtype, threads, why, guard=guard)

    def declining_gpu(data, *a, **k):
        with lock:
            gpu_calls[id(data)] += 1
        if data == victim:
            raise _host.GpuDeclined("test: declined after the GPU worker took it")
        return real_gpu(data, *a, **k)
    ej._cpu, _decode.decode = counting_cpu, declining_gpu
    try:
        out = ej.decode_batch(datas, prefer="gpu", cpu_workers=3)
    finally:
        ej._cpu, _decode.decode = real_cpu, real_gpu
    assert len(out) == len(datas)
    for i, (img, w) in enumerate(zip(out, want)):
        assert h(img) == w, i                     # in input order, and equal to OpenJPEG's
    # every entry decoded once: by the GPU or by the CPU, never both and never twice. datas holds each BASE object
    # several times, so the calls are counted per object against its number of entries
    for obj in BASE:
        n_entries = sum(1 for d in datas if d is obj)
        gpu = gpu_calls[id(obj)]
        cpu = sum(c for (k, _), c in calls.items() if k == id(obj))
        if obj is victim:
            assert cpu == n_entries, (cpu, n_entries)            # each declined entry went to the CPU once
            assert gpu <= n_entries
            assert all(img.path == "cpu" for img, d in zip(out, datas) if d is obj)
        else:
            assert gpu + cpu == n_entries, (gpu, cpu, n_entries)   # no entry decoded twice


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
