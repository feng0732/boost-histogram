from __future__ import annotations

import threading

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import boost_histogram as bh


def _make_hist(n: int, seed: int, *, meta_tag: int | None = None):
    """Build a filled 2D Double histogram with mutable Python metadata."""
    tag = seed if meta_tag is None else meta_tag
    meta_x = {"name": f"x{tag}", "tags": ["a", "b", tag],
              "nested": {"values": [tag, tag + 1, {"k": tag}]}}
    meta_y = {"name": f"y{tag}", "items": [{"i": j, "vec": [j, j + 1]} for j in range(4)]}
    h = bh.Histogram(
        bh.axis.Regular(n, 0.0, 1.0, metadata=meta_x),
        bh.axis.Regular(n, 0.0, 1.0, metadata=meta_y),
        storage=bh.storage.Double(),
    )
    rng = np.random.default_rng(seed)
    ref = rng.random(h.view(flow=True).shape)
    h.view(flow=True)[:] = ref
    return h, ref, meta_x


def _run_threads(nthreads: int, worker):
    """Run ``worker(i, start, done)`` on ``nthreads`` threads behind barriers."""
    start = threading.Barrier(nthreads + 1)
    done = threading.Barrier(nthreads + 1)
    errors: list[BaseException] = []

    def target(i: int) -> None:
        try:
            start.wait()
            worker(i)
            done.wait()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            errors.append(exc)
            try:
                done.wait()
            except threading.BrokenBarrierError:
                pass

    threads = [threading.Thread(target=target, args=(i,)) for i in range(nthreads)]
    for thread in threads:
        thread.start()
    start.wait()
    done.wait()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def test_threaded_bulk_ops_numeric_and_metadata():
    n = 96
    nthreads = 4
    mains = [_make_hist(n, 100 + i) for i in range(nthreads)]
    pairs = [
        (_make_hist(n, 200 + i, meta_tag=500 + i), _make_hist(n, 300 + i, meta_tag=500 + i))
        for i in range(nthreads)
    ]

    def worker(i: int) -> None:
        h, ref, meta = mains[i]
        a, ra, _ = pairs[i][0]
        b, rb, _ = pairs[i][1]

        # Deep copy: values and metadata match, storage is independent.
        copied = h.copy()
        assert_array_equal(copied.view(flow=True), ref)
        assert copied.axes[0].metadata == meta
        copied.view(flow=True)[:] = 0.0
        assert_array_equal(h.view(flow=True), ref)

        # Clear empties the bins but keeps the Python metadata.
        h.reset()
        assert np.all(h.view(flow=True) == 0.0)
        assert h.axes[0].metadata == meta
        h.view(flow=True)[:] = ref

        # In-place add/sub on independent pairs with equal axes/metadata.
        a.__iadd__(b)
        assert_allclose(a.view(flow=True), ra + rb)
        a.view(flow=True)[:] = ra
        a.__isub__(b)
        assert_allclose(a.view(flow=True), ra - rb)
        a.view(flow=True)[:] = ra

        # High-level operators return correct results without mutating operands.
        summed = a + b
        assert_allclose(summed.view(flow=True), ra + rb)
        diffed = a - b
        assert_allclose(diffed.view(flow=True), ra - rb)
        assert_array_equal(a.view(flow=True), ra)
        assert_array_equal(b.view(flow=True), rb)

    _run_threads(nthreads, worker)

    # Source histograms and their mutable metadata are untouched overall.
    for i, (h, ref, meta) in enumerate(mains):
        assert_array_equal(h.view(flow=True), ref)
        assert meta["tags"] == ["a", "b", 100 + i]
        assert meta["nested"]["values"][0] == 100 + i


def test_threaded_copy_metadata_copy_semantics():
    n = 64
    nthreads = 4
    sources = [_make_hist(n, 400 + i) for i in range(nthreads)]
    copies: list[bh.Histogram] = []
    copies_lock = threading.Lock()

    def worker(i: int) -> None:
        h, _, meta = sources[i]
        deep = h.copy()
        shallow = h.copy(deep=False)

        # Default copy is a deep copy of the mutable Python metadata.
        assert deep.axes[0].metadata == meta
        assert deep.axes[0].metadata is not meta
        assert deep.axes[0].metadata["nested"] is not meta["nested"]

        # deep=False keeps the metadata values shared (documented semantics).
        assert shallow.axes[0].metadata is h.axes[0].metadata

        # Mutating a deep copy's nested metadata must not reach the source.
        deep.axes[0].metadata["tags"].append("thread-mutation")
        deep.axes[0].metadata["nested"]["values"][0] = -1
        with copies_lock:
            copies.append(deep)

    _run_threads(nthreads, worker)

    for i, (h, _, meta) in enumerate(sources):
        assert "thread-mutation" not in meta["tags"]
        assert meta["nested"]["values"][0] == 400 + i

    # Keep copies alive until the end so their ownership/lifetime is exercised
    # after the worker threads have finished.
    assert len(copies) == nthreads
    del copies


def test_threaded_reset_on_independent_histograms():
    n = 128
    nthreads = 8
    hists = [_make_hist(n, 700 + i) for i in range(nthreads)]

    def worker(i: int) -> None:
        h, _, meta = hists[i]
        for _ in range(3):
            h.reset()
            assert np.all(h.view(flow=True) == 0.0)
            assert h.axes[0].metadata == meta
            h.view(flow=True)[:] = np.random.default_rng(900 + i).random(
                h.view(flow=True).shape
            )

    _run_threads(nthreads, worker)
