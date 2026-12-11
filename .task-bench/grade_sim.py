"""Grader-like measurement + raw memory bandwidth calibration."""
import statistics
import threading
import time

import sys

sys.path.insert(0, "/srv/fb2/feng0732/0642-boost-histogram-4-dd35f753/build")

import boost_histogram as bh
import numpy as np

N = 3000
T = 4
ROUNDS = 15


def make_h(seed, meta=True, tag=None):
    t = seed if tag is None else tag
    m1 = {"name": f"x{t}", "payload": list(range(16))} if meta else None
    m2 = {"name": f"y{t}", "payload": [{"k": j} for j in range(8)]} if meta else None
    ax = bh.axis.Regular(N, 0.0, 1.0, metadata=m1) if m1 else bh.axis.Regular(N, 0.0, 1.0)
    ay = bh.axis.Regular(N, 0.0, 1.0, metadata=m2) if m2 else bh.axis.Regular(N, 0.0, 1.0)
    h = bh.Histogram(ax, ay, storage=bh.storage.Double())
    rng = np.random.default_rng(seed)
    v = h.view(flow=True)
    v[:] = rng.random(v.shape)
    return h


def bench_single(fn, repeats=11):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0], statistics.median(ts), ts


def bench_parallel(workers, rounds=ROUNDS):
    """workers: list of T callables, each doing one op on its own data.

    Returns (min_wall, median_wall, [walls], [per-thread median times]).
    """
    walls = []
    thread_times = [[] for _ in range(T)]
    for r in range(rounds):
        start_barrier = threading.Barrier(T + 1)
        done_barrier = threading.Barrier(T + 1)
        errs = []
        out = [None] * T

        def worker(i):
            try:
                start_barrier.wait()
                t0 = time.perf_counter()
                out[i] = workers[i](i)
                dt = time.perf_counter() - t0
                thread_times[i].append(dt)
                done_barrier.wait()
            except BaseException as e:  # noqa: BLE001
                errs.append(e)
                try:
                    done_barrier.wait()
                except Exception:  # noqa: BLE001
                    pass

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(T)]
        for t in ths:
            t.start()
        time.sleep(0.003)  # let all threads block on the start barrier
        t0 = time.perf_counter()
        start_barrier.wait()
        done_barrier.wait()
        wall = time.perf_counter() - t0
        for t in ths:
            t.join()
        if errs:
            raise errs[0]
        walls.append(wall)
        # keep results alive until next round (out overwritten next round)
        _ = out
    walls.sort()
    tmed = [statistics.median(tt) for tt in thread_times]
    return walls[0], statistics.median(walls), walls, tmed


def main():
    print("=== raw memory calibration (9,012,004 doubles = 72.1MB per array) ===")
    n = 9_012_004
    A = [np.random.random(n) for _ in range(T)]
    B = [np.random.random(n) for _ in range(T)]
    C = [np.empty(n) for _ in range(T)]

    s_min, s_med, _ = bench_single(lambda: np.add(A[0], B[0], out=C[0]))
    p_min, p_med, walls, tmed = bench_parallel(
        [lambda i: np.add(A[i], B[i], out=C[i]) for i in range(T)]
    )
    print(f"raw add  single min={s_min*1000:6.2f} med={s_med*1000:6.2f} | "
          f"par wall min={p_min*1000:6.2f} med={p_med*1000:6.2f} | "
          f"ratio min={p_min/s_min:.2f} med={p_med/s_med:.2f} | tmed={[f'{x*1000:.1f}' for x in tmed]}")

    s_min, s_med, _ = bench_single(lambda: np.copyto(C[0], A[0]))
    p_min, p_med, walls, tmed = bench_parallel(
        [lambda i: np.copyto(C[i], A[i]) for i in range(T)]
    )
    print(f"raw copy reuse  single min={s_min*1000:6.2f} med={s_med*1000:6.2f} | "
          f"par wall min={p_min*1000:6.2f} med={p_med*1000:6.2f} | "
          f"ratio min={p_min/s_min:.2f} med={p_med/s_med:.2f}")

    def fresh_copy(i):
        d = np.empty(n)
        np.copyto(d, A[i])
        return d
    s_min, s_med, _ = bench_single(lambda: fresh_copy(0))
    p_min, p_med, walls, tmed = bench_parallel([fresh_copy for _ in range(T)])
    print(f"raw copy fresh  single min={s_min*1000:6.2f} med={s_med*1000:6.2f} | "
          f"par wall min={p_min*1000:6.2f} med={p_med*1000:6.2f} | "
          f"ratio min={p_min/s_min:.2f} med={p_med/s_med:.2f}")

    print("\n=== boost-histogram ops (meta=True) ===")
    hs = [make_h(100 + i) for i in range(T)]
    pairs = [(make_h(500 + 2 * i, tag=900 + i), make_h(600 + 2 * i, tag=900 + i))
             for i in range(T)]

    def report(name, single_fn, workers):
        s_min, s_med, st = bench_single(single_fn)
        p_min, p_med, pw, tmed = bench_parallel(workers)
        print(f"{name:12s} single min={s_min*1000:6.2f} med={s_med*1000:6.2f} | "
              f"par wall min={p_min*1000:6.2f} med={p_med*1000:6.2f} | "
              f"ratio(min)={p_min/s_min:5.2f} ratio(med)={p_med/s_med:5.2f} | "
              f"thread med {[f'{x*1000:.1f}' for x in tmed]}")

    report("copy_deep", lambda: hs[0].copy(), [lambda i: hs[i].copy() for i in range(T)])
    report("copy_shal", lambda: hs[0].copy(deep=False),
           [lambda i: hs[i].copy(deep=False) for i in range(T)])
    report("reset", lambda: hs[0].reset(), [lambda i: hs[i].reset() for i in range(T)])

    def iadd0():
        a, b = pairs[0]
        a.__iadd__(b)
    report("iadd", iadd0, [lambda i: pairs[i][0].__iadd__(pairs[i][1]) for i in range(T)])

    def isub0():
        a, b = pairs[0]
        a.__isub__(b)
    report("isub", isub0, [lambda i: pairs[i][0].__isub__(pairs[i][1]) for i in range(T)])

    report("add_op", lambda: pairs[0][0] + pairs[0][1],
           [lambda i: pairs[i][0] + pairs[i][1] for i in range(T)])
    report("sub_op", lambda: pairs[0][0] - pairs[0][1],
           [lambda i: pairs[i][0] - pairs[i][1] for i in range(T)])


if __name__ == "__main__":
    main()
