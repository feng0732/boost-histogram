"""Correctness + metadata semantics + concurrency stress for the GIL-parallel
bulk ops. Run with the project venv python (PYTHONPATH=build)."""
import gc
import sys
import threading
import traceback

sys.path.insert(0, "/srv/fb2/feng0732/0642-boost-histogram-4-dd35f753/build")

import boost_histogram as bh
import numpy as np

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def make_axis_pair(n, tag, rich_meta=True):
    if rich_meta:
        meta_x = {"name": f"x{tag}", "tags": ["a", "b", tag],
                  "nested": {"vals": [tag, tag + 1, {"k": tag}]}}
        meta_y = {"name": f"y{tag}", "tags": [tag * 2],
                  "payload": [{"i": j, "vec": [j, j + 1]} for j in range(5)]}
    else:
        meta_x = meta_y = None
    ax = bh.axis.Regular(n, 0.0, 1.0, metadata=meta_x) if meta_x else bh.axis.Regular(n, 0.0, 1.0)
    ay = bh.axis.Regular(n, 0.0, 1.0, metadata=meta_y) if meta_y else bh.axis.Regular(n, 0.0, 1.0)
    return ax, ay, meta_x, meta_y


def make_hist(n, seed, rich_meta=True, tag=None):
    tag = seed if tag is None else tag
    ax, ay, mx, my = make_axis_pair(n, tag, rich_meta)
    h = bh.Histogram(ax, ay, storage=bh.storage.Double())
    rng = np.random.default_rng(seed)
    v = h.view(flow=True)
    ref = rng.random(v.shape)
    v[:] = ref
    return h, ref, mx, my


def verify_metadata_deep(h_orig, h_copy, tag):
    # deep copy: equal values, independent nested mutable objects
    check(h_orig == h_copy, f"{tag}: deep copy equality")
    omx = h_orig.axes[0].metadata
    cmx = h_copy.axes[0].metadata
    check(omx == cmx, f"{tag}: deep metadata equal")
    check(omx is not cmx, f"{tag}: deep metadata dict not same object")
    check(omx["nested"] is not cmx["nested"], f"{tag}: deep nested dict copied")
    check(omx["nested"]["vals"][2] is not cmx["nested"]["vals"][2],
          f"{tag}: deep nested mutable copied")
    # mutate copy metadata -> original untouched
    cmx["tags"].append("MUTATED")
    cmx["nested"]["vals"][0] = 999999
    check("MUTATED" not in omx["tags"], f"{tag}: deep metadata mutation isolated (tags)")
    check(omx["nested"]["vals"][0] != 999999, f"{tag}: deep metadata mutation isolated (nested)")
    # numeric independence: mutate copy bins, source unchanged
    cv = h_copy.view(flow=True)
    ov = h_orig.view(flow=True)
    before = ov.copy()
    cv[:] = 12345.0
    check(np.array_equal(ov, before), f"{tag}: deep copy numeric isolation")


def verify_metadata_shallow(h_orig, h_shallow, tag):
    check(h_orig == h_shallow, f"{tag}: shallow copy equality")
    # deep=False shares the axis metadata values (documented behavior)
    check(h_orig.axes[0].metadata is h_shallow.axes[0].metadata,
          f"{tag}: shallow shares metadata value object")
    check(h_orig.axes[0].metadata == h_shallow.axes[0].metadata,
          f"{tag}: shallow metadata equal")


def correctness_single_thread():
    print("== single-thread semantics ==")
    n = 128
    h, ref, mx, my = make_hist(n, 1)
    # deep copy semantics
    hd = h.copy()
    verify_metadata_deep(h, hd, "deep")
    # shallow semantics on a fresh source (hd was mutated above)
    h2, _, _, _ = make_hist(n, 2)
    hs = h2.copy(deep=False)
    verify_metadata_shallow(h2, hs, "shallow")
    # raw C++ __copy__ shares metadata handle semantics (copy ctor)
    rc = h._hist.__copy__()
    check(rc.axis(0).raw_metadata is h._hist.axis(0).raw_metadata or
          rc.axis(0).raw_metadata == h._hist.axis(0).raw_metadata,
          "raw cpp copy metadata present/equal")
    # reset
    hr = h.copy()
    hr.reset()
    check(np.all(hr.view(flow=True) == 0.0), "reset zeros all bins")
    check(hr.axes[0].metadata == mx, "reset preserves metadata")
    # add/sub numeric (axes including metadata must compare equal)
    a, ra, _, _ = make_hist(n, 11, tag=77)
    b, rb, _, _ = make_hist(n, 22, tag=77)
    a_add = a.copy()
    a_add.__iadd__(b)
    expect = ra + rb
    check(np.allclose(a_add.view(flow=True), expect), "iadd numeric")
    a_sub = a.copy()
    a_sub.__isub__(b)
    check(np.allclose(a_sub.view(flow=True), ra - rb), "isub numeric")
    # high-level operators
    check(np.allclose((a + b).view(flow=True), ra + rb), "add operator numeric")
    check(np.allclose((a - b).view(flow=True), ra - rb), "sub operator numeric")
    # original a unchanged by operator paths
    check(np.allclose(a.view(flow=True), ra), "operator leaves operands unchanged")
    # gc churn to exercise ownership of returned copies
    for _ in range(50):
        x = h.copy()
        y = h.copy(deep=False)
        z = h._hist.__deepcopy__({})
        del x, y, z
    gc.collect()
    print("single-thread checks done, failures:", len(FAILURES))


def concurrent_round(n, rounds, nthreads, label):
    print(f"== concurrent stress: n={n} rounds={rounds} threads={nthreads} ({label}) ==")
    # per-thread independent data
    ctx = []
    for i in range(nthreads):
        h, ref, mx, my = make_hist(n, 1000 + i)
        a, ra, _, _ = make_hist(n, 2000 + 10 * i, tag=500 + i)
        b, rb, _, _ = make_hist(n, 3000 + 10 * i, tag=500 + i)
        ctx.append(dict(h=h, ref=ref, mx=mx, my=my, a=a, ra=ra, b=b, rb=rb,
                        meta_snapshot=(list(mx["tags"]), mx["nested"]["vals"][0])))
    errors = []

    def worker(i, r, start_barrier, done_barrier):
        c = ctx[i]
        try:
            start_barrier.wait()
            # copy deep + metadata checks
            cp = c["h"].copy()
            check(np.allclose(cp.view(flow=True), c["ref"]),
                  f"{label} t{i} r{r}: copy values")
            check(cp.axes[0].metadata == c["mx"], f"{label} t{i} r{r}: copy meta")
            # mutate copy metadata, ensure source intact
            cp.axes[0].metadata["tags"].append(f"t{i}-{r}")
            check(f"t{i}-{r}" not in c["mx"]["tags"], f"{label} t{i} r{r}: meta isolation")
            del cp
            # shallow copy shares metadata values
            csh = c["h"].copy(deep=False)
            check(csh.axes[0].metadata is c["h"].axes[0].metadata,
                  f"{label} t{i} r{r}: shallow share")
            del csh
            # reset on the shared source hist then restore values
            c["h"].reset()
            check(np.all(c["h"].view(flow=True) == 0.0), f"{label} t{i} r{r}: reset zero")
            check(c["h"].axes[0].metadata == c["mx"], f"{label} t{i} r{r}: reset meta intact")
            c["h"].view(flow=True)[:] = c["ref"]
            # in-place add/sub on independent pair
            c["a"].__iadd__(c["b"])
            check(np.allclose(c["a"].view(flow=True), c["ra"] + c["rb"]),
                  f"{label} t{i} r{r}: iadd values")
            c["a"].view(flow=True)[:] = c["ra"]  # restore
            c["a"].__isub__(c["b"])
            check(np.allclose(c["a"].view(flow=True), c["ra"] - c["rb"]),
                  f"{label} t{i} r{r}: isub values")
            c["a"].view(flow=True)[:] = c["ra"]
            # high-level ops produce correct results and don't mutate inputs
            s = c["a"] + c["b"]
            check(np.allclose(s.view(flow=True), c["ra"] + c["rb"]),
                  f"{label} t{i} r{r}: + op")
            d = c["a"] - c["b"]
            check(np.allclose(d.view(flow=True), c["ra"] - c["rb"]),
                  f"{label} t{i} r{r}: - op")
            check(np.allclose(c["a"].view(flow=True), c["ra"]),
                  f"{label} t{i} r{r}: operands untouched after + / -")
            done_barrier.wait()
        except BaseException:  # noqa: BLE001
            errors.append(traceback.format_exc())
            try:
                done_barrier.wait()
            except Exception:  # noqa: BLE001
                pass

    for r in range(rounds):
        start_barrier = threading.Barrier(nthreads + 1)
        done_barrier = threading.Barrier(nthreads + 1)
        ths = [threading.Thread(target=worker,
                                args=(i, r, start_barrier, done_barrier))
               for i in range(nthreads)]
        for t in ths:
            t.start()
        start_barrier.wait()
        done_barrier.wait()
        for t in ths:
            t.join()
        if r % 2 == 0:
            gc.collect()
    if errors:
        FAILURES.append(f"{label}: worker exception")
        print("\n".join(errors[:3]))
    # global isolation: every context's metadata snapshot unaffected by others
    for i, c in enumerate(ctx):
        tags0, v0 = c["meta_snapshot"]
        check(c["mx"]["tags"][:len(tags0)] == tags0, f"{label} ctx{i}: source metadata not corrupted")
        check(c["mx"]["nested"]["vals"][0] == v0, f"{label} ctx{i}: nested meta intact")
    gc.collect()
    print(f"{label} done; total failures so far: {len(FAILURES)}")


def main():
    correctness_single_thread()
    concurrent_round(n=128, rounds=8, nthreads=4, label="small-stress")
    concurrent_round(n=512, rounds=3, nthreads=4, label="mid-stress")
    concurrent_round(n=3000, rounds=2, nthreads=4, label="full-3000")
    # extra thread count on small hists
    concurrent_round(n=64, rounds=5, nthreads=8, label="eight-threads")
    print("\n================ RESULT ================")
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES")
        for f in FAILURES[:50]:
            print(" -", f)
        sys.exit(1)
    print("ALL CORRECTNESS/CONCURRENCY CHECKS PASSED")


if __name__ == "__main__":
    main()
