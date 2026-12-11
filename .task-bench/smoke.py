import time, sys
sys.path.insert(0, "/srv/fb2/feng0732/0642-boost-histogram-4-dd35f753/build")
import boost_histogram as bh
import numpy as np

print("bh version:", getattr(bh, "__version__", "?"))
ax = bh.axis.Regular(3000, 0.0, 1.0, metadata={"name": "x", "payload": [1, 2, 3]})
ay = bh.axis.Regular(3000, 0.0, 1.0, metadata={"name": "y", "payload": [4, 5, 6]})
h = bh.Histogram(ax, ay, storage=bh.storage.Double())
print("size:", h.size, "storage:", h.storage_type)
rng = np.random.default_rng(0)
h.fill(rng.random(2_000_000), rng.random(2_000_000))
print("sum:", h.sum())

# quick single-op timings
def timeit(fn, n=5):
    fn()  # warm
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts), sum(ts)/len(ts)

print("copy(deep=True)  min/avg: %.4f %.4f" % timeit(lambda: h.copy()))
print("copy(deep=False) min/avg: %.4f %.4f" % timeit(lambda: h.copy(deep=False)))
h2 = h.copy()
print("reset            min/avg: %.4f %.4f" % timeit(lambda: h.reset()))
h.fill(rng.random(1000), rng.random(1000))
ha = h.copy(); hb = h.copy()
print("iadd             min/avg: %.4f %.4f" % timeit(lambda: ha.__iadd__(hb)))
print("isub             min/avg: %.4f %.4f" % timeit(lambda: ha.__isub__(hb)))
print("add op           min/avg: %.4f %.4f" % timeit(lambda: h + h2))
print("sub op           min/avg: %.4f %.4f" % timeit(lambda: h - h2))
