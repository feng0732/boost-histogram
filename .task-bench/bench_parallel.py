"""Reproduce the 4-thread scaling scenario from the task.

Each of 4 Python threads owns independent 3000x3000 Double histograms and
performs one bulk operation (copy / reset / add / sub). Compares the
parallel wall time against the single-thread time of one operation.
"""
import argparse
import threading
import time
from statistics import median

import sys

sys.path.insert(0, "/srv/fb2/feng0732/0642-boost-histogram-4-dd35f753/build")

import boost_histogram as bh
import numpy as np

N = 3000
NTHREADS = 4
ROUNDS = 7


def make_hist(seed: int, with_meta: bool = True, meta_tag: int | None = None) -> bh.Histogram:
    tag = seed if meta_tag is None else meta_tag
    kw = {"metadata": {"name": f"x{tag}", "payload": list(range(16))}} if with_meta else {}
    ax = bh.axis.Regular(N, 0.0, 1.0, **kw)
    meta_y = {"name": f"y{tag}", "payload": [{"k": j, "v": [j, j + 1]} for j in range(8)]}
    kw2 = {"metadata": meta_y} if with_meta else {}
    ay = bh.axis.Regular(N, 0.0, 1.0, **kw2)
    h = bh.Histogram(ax, ay, storage=bh.storage.Double())
    rng = np.random.default_rng(seed)
    h.fill(rng.random(300_000), rng.random(300_000))
    # sprinkle values across all bins so every cell is touched
    v = h.view(flow=True)
    v[:] = rng.random(v.shape) * 1e-6
    return h


def make_pair(i: int, with_meta: bool) -> tuple[bh.Histogram, bh.Histogram]:
    # Add/sub require axes equal *including metadata*; both sides use the same
    # metadata content (separate but equal dicts), as a real workload would.
    a = make_hist(2000 + i, with_meta, meta_tag=700 + i)
    b = make_hist(3000 + i, with_meta, meta_tag=700 + i)
    return a, b


def op_copy_deep(h):
    return h.copy()


def op_copy_shallow(h):
    return h.copy(deep=False)


def op_reset(h):
    return h.reset()


def op_iadd(pair):
    a, b = pair
    return a.__iadd__(b)


def op_isub(pair):
    a, b = pair
    return a.__isub__(b)


def op_add(pair):
    a, b = pair
    return a + b


def op_sub(pair):
    a, b = pair
    return a - b


OPS = {
    "copy_deep": op_copy_deep,
    "copy_shallow": op_copy_shallow,
    "reset": op_reset,
    "iadd": op_iadd,
    "isub": op_isub,
    "add": op_add,
    "sub": op_sub,
}


def single_time(op, setup_arg, repeats=9):
    op(setup_arg)  # warm
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        op(setup_arg)
        ts.append(time.perf_counter() - t0)
    return min(ts), median(ts)


def parallel_time(op, args_per_thread, rounds=ROUNDS):
    """args_per_thread: list of 4 arguments, one per thread."""
    barrier = threading.Barrier(NTHREADS + 1)
    results = [None] * NTHREADS
    errors = []

    def worker(i):
        try:
            barrier.wait()
            t0 = time.perf_counter()
            results[i] = op(args_per_thread[i])
            dt = time.perf_counter() - t0
            results[i] = (results[i], dt)
            barrier.wait()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.wait()

    # warmup round (threads spawned once per measured round below is more
    # representative of the grader; here warm with a single spawn)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(NTHREADS)]
    for t in threads:
        t.start()
    barrier.wait()
    barrier.wait()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]

    walls = []
    per_thread = []
    for _ in range(rounds):
        barrier = threading.Barrier(NTHREADS + 1)
        errors.clear()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(NTHREADS)]
        for t in threads:
            t.start()
        # release all workers as close together as possible
        time.sleep(0.002)
        t0 = time.perf_counter()
        barrier.wait()
        barrier.wait()  # workers finish inside second wait? no: workers hit
        # the second barrier after timing their op; main waits on it too.
        wall = time.perf_counter() - t0
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        walls.append(wall)
        per_thread.append([r[1] for r in results])
    return min(walls), median(walls), min(min(p) for p in per_thread), max(max(p) for p in per_thread)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="+", choices=list(OPS), default=list(OPS))
    ap.add_argument("--meta", action="store_true", default=True)
    ap.add_argument("--no-meta", dest="meta", action="store_false")
    args = ap.parse_args()

    print(f"python={sys.version.split()[0]}  n={N}x{N}  threads={NTHREADS}  meta={args.meta}")
    print(f"bh={bh.__version__}")

    # Build per-thread data sets.
    hs = [make_hist(1000 + i, args.meta) for i in range(NTHREADS)]
    pairs = [make_pair(i, args.meta) for i in range(NTHREADS)]

    for name in args.ops:
        op = OPS[name]
        if name in ("iadd", "isub", "add", "sub"):
            single_arg = pairs[0]
            par_args = pairs
        else:
            single_arg = hs[0]
            par_args = hs

        s_min, s_med = single_time(op, single_arg)
        p_min, p_med, tmin, tmax = parallel_time(op, par_args)
        print(
            f"{name:14s} single min={s_min*1000:8.2f}ms med={s_med*1000:8.2f} | "
            f"par wall min={p_min*1000:8.2f}ms med={p_med*1000:8.2f} "
            f"[thread {tmin*1000:7.2f}..{tmax*1000:7.2f}] | "
            f"ratio min={p_min/s_min:5.2f} med={p_med/s_med:5.2f}"
        )


if __name__ == "__main__":
    main()
