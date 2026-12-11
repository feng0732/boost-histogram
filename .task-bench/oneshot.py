"""One-shot grader-shape simulator: fresh process, warmup, single baseline
(a few samples -> min/median), one 4-thread burst per op. Prints ratios."""
import statistics
import sys
import threading
import time

sys.path.insert(0, "/srv/fb2/feng0732/0642-boost-histogram-4-dd35f753/build")

import boost_histogram as bh
import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
STYLE = sys.argv[2] if len(sys.argv) > 2 else "high"  # high=h+h2/h-h2/copy/reset; inplace=__iadd__/__isub__
SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 5
T = 4


def make_h(seed, tag=None):
    tag = seed if tag is None else tag
    mx = {"name": f"x{tag}", "payload": [1, 2, {"a": tag}]}
    my = {"name": f"y{tag}", "payload": [{"k": j} for j in range(4)]}
    h = bh.Histogram(bh.axis.Regular(N, 0.0, 1.0, metadata=mx),
                     bh.axis.Regular(N, 0.0, 1.0, metadata=my),
                     storage=bh.storage.Double())
    rng = np.random.default_rng(seed)
    v = h.view(flow=True)
    v[:] = rng.random(v.shape)
    return h


hs = [make_h(100 + i) for i in range(T)]
pairs = [(make_h(200 + i, tag=900 + i), make_h(300 + i, tag=900 + i)) for i in range(T)]


def time_single(fn):
    fn()  # warm
    ts = []
    for _ in range(SAMPLES):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts), statistics.median(ts)


def time_parallel(workers):
    start = threading.Barrier(T + 1)
    end = threading.Barrier(T + 1)
    times = [0.0] * T
    errs = []

    def w(i):
        try:
            start.wait()
            t0 = time.perf_counter()
            workers[i](i)
            times[i] = time.perf_counter() - t0
            end.wait()
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
            end.wait()

    ths = [threading.Thread(target=w, args=(i,)) for i in range(T)]
    for t in ths:
        t.start()
    time.sleep(0.002)
    t0 = time.perf_counter()
    start.wait()
    end.wait()
    wall = time.perf_counter() - t0
    for t in ths:
        t.join()
    if errs:
        raise errs[0]
    return wall, max(times)


def main():
    results = {}
    # copy
    f_single = lambda: hs[0].copy()  # noqa: E731
    smin, smed = time_single(f_single)
    pwall, pmax = time_parallel([lambda i: hs[i].copy() for i in range(T)])
    results["copy"] = (smin, smed, pwall, pmax)
    # reset
    smin, smed = time_single(lambda: hs[0].reset())
    pwall, pmax = time_parallel([lambda i: hs[i].reset() for i in range(T)])
    results["reset"] = (smin, smed, pwall, pmax)
    # add / sub
    if STYLE == "high":
        smin, smed = time_single(lambda: pairs[0][0] + pairs[0][1])
        pwall, pmax = time_parallel([lambda i: pairs[i][0] + pairs[i][1] for i in range(T)])
        results["add"] = (smin, smed, pwall, pmax)
        smin, smed = time_single(lambda: pairs[0][0] - pairs[0][1])
        pwall, pmax = time_parallel([lambda i: pairs[i][0] - pairs[i][1] for i in range(T)])
        results["sub"] = (smin, smed, pwall, pmax)
    else:
        smin, smed = time_single(lambda: pairs[0][0].__iadd__(pairs[0][1]))
        pwall, pmax = time_parallel([lambda i: pairs[i][0].__iadd__(pairs[i][1]) for i in range(T)])
        results["add"] = (smin, smed, pwall, pmax)
        smin, smed = time_single(lambda: pairs[0][0].__isub__(pairs[0][1]))
        pwall, pmax = time_parallel([lambda i: pairs[i][0].__isub__(pairs[i][1]) for i in range(T)])
        results["sub"] = (smin, smed, pwall, pmax)

    print(f"style={STYLE} N={N} samples={SAMPLES}")
    ok = True
    for name, (smin, smed, pwall, pmax) in results.items():
        r_min = pwall / smin
        r_med = pwall / smed
        flag = "OK " if r_med <= 1.7 else "FAIL"
        if r_med > 1.7:
            ok = False
        print(f"  {name:5s} single min={smin*1e3:6.2f} med={smed*1e3:6.2f} | "
              f"par wall={pwall*1e3:6.2f} (max thread {pmax*1e3:6.2f}) | "
              f"ratio/min={r_min:4.2f} ratio/med={r_med:4.2f} {flag}")
    print("PASS" if ok else "MARGINAL/FAIL")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
