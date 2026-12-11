// Copyright 2026 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <bh_python/pybind11.hpp>

#include <boost/histogram/detail/axes.hpp>
#include <boost/histogram/detail/detect.hpp>
#include <boost/histogram/histogram.hpp>
#include <boost/histogram/unsafe_access.hpp>

#include <type_traits>
#include <utility>

namespace bh_python {
namespace bulk_ops {

// This header provides GIL-aware implementations of the bulk histogram
// operations (copy, reset, element-wise add and subtract).
//
// The Python bindings historically ran these operations while holding the
// GIL, so when several Python threads each operate on their own large
// histogram the native loops were serialized and scaled like a single
// thread.  The implementations below keep every interaction with Python
// objects (notably the py::dict axis metadata and Python callable
// transforms) on the GIL-held path and release the GIL only around the
// pure-C++ work over the raw storage buffers.  Each call operates on
// independent histogram objects, so the GIL-free regions never touch
// Python state of another thread.

/// Check that two histograms have equal axes (geometry *and* metadata).
///
/// For the Python binding the axis metadata is a `py::dict`, so the
/// comparison may invoke the Python C API.  Must be called with the GIL
/// held (which is the case for every pybind11 entry point).
template <class H>
bool axes_equal(const H& lhs, const H& rhs) {
    return bh::detail::axes_equal(bh::unsafe_access::axes(lhs),
                                  bh::unsafe_access::axes(rhs));
}

/// Deep-copy a histogram with the expensive storage copy running without
/// the GIL.
///
/// The result is equivalent to the copy constructor `H(self)`:
///   * the axes are copied while the GIL is held, which duplicates the
///     axis variants and their `py::object` metadata/transform handles
///     (these copies perform Py_INCREF and therefore need the GIL);
///   * the copied axes are then moved into the destination (moving a
///     `py::object` only transfers the pointer, no refcount operations);
///   * the storage is copy-assigned, which duplicates the raw cell buffer
///     (the dominant cost for large Double histograms) with the GIL
///     released;
///   * the linearization offset is copied.
///
/// Returns an owning raw pointer following the same convention as the
/// `__deepcopy__` binding (pybind11 takes ownership of the returned object).
template <class H>
H* copy_histogram(const H& self) {
    // GIL is held on entry (pybind11 does not release it for Python->C++
    // calls). Copy the axes and all Python-owned handles first.
    typename H::axes_type axes_copy = bh::unsafe_access::axes(self);

    // Default construction only initializes C++ members (empty axis vector,
    // default storage, null mutex).
    H* dst = new H();

    {
        // No Python C-API calls may happen in this scope: axis handles are
        // only moved and the storage copy touches raw C++ cells.
        const py::gil_scoped_release release;

        bh::unsafe_access::axes(*dst)    = std::move(axes_copy);
        bh::unsafe_access::storage(*dst) = bh::unsafe_access::storage(self);
        bh::unsafe_access::offset(*dst)  = bh::unsafe_access::offset(self);
    }

    return dst;
}

/// Reset all bins to their default values.  `histogram::reset` only touches
/// the storage buffer; axes and their metadata are never accessed, so the
/// whole operation is safe to run without the GIL.
template <class H>
void reset_histogram(H& self) {
    const py::gil_scoped_release release;
    self.reset();
}

namespace detail {

// Run the exact cell-wise loop used by boost::histogram's fast
// operator+=/-= branches, with the GIL released for the loop.
template <class H, class Op>
void cellwise(H& self, const H& rhs, Op op) {
    auto& storage = bh::unsafe_access::storage(self);
    auto rhs_it   = bh::unsafe_access::storage(rhs).begin();

    const py::gil_scoped_release release;
    for(auto&& cell : storage) {
        op(cell, *rhs_it++);
    }
}

} // namespace detail

/// Fast path for `operator+=` when the axes compare equal.  The caller must
/// have run `axes_equal` with the GIL held.  Addition is supported by every
/// registered storage (the original binding registered `__iadd__`
/// unconditionally).
template <class H>
void add_equal_cells(H& self, const H& rhs) {
    detail::cellwise(
        self, rhs, [](auto& lhs_cell, const auto& rhs_cell) { lhs_cell += rhs_cell; });
}

/// Fast path for `operator-=` when the axes compare equal.  Only instantiate
/// for histogram types that actually support subtraction (see
/// `register_isub`).
template <class H>
void sub_equal_cells(H& self, const H& rhs) {
    detail::cellwise(
        self, rhs, [](auto& lhs_cell, const auto& rhs_cell) { lhs_cell -= rhs_cell; });
}

/// In-place addition with a GIL-parallel bulk loop and exact fallback
/// semantics for non-equal axes (growing-axis merging or validation errors).
template <class H>
H& iadd(H& self, const H& rhs) {
    if(axes_equal(self, rhs)) {
        add_equal_cells(self, rhs);
        return self;
    }
    return self += rhs;
}

/// In-place subtraction with a GIL-parallel bulk loop and exact fallback.
/// Only call for types where `H -= H` is valid.
template <class H>
H& isub(H& self, const H& rhs) {
    if(axes_equal(self, rhs)) {
        sub_equal_cells(self, rhs);
        return self;
    }
    return self -= rhs;
}

/// Register the optimized `__isub__` binding only for histogram types that
/// support histogram subtraction.  For storages without `operator-=`
/// (Weight, Mean, WeightedMean, AtomicInt64, ...) no `__isub__` attribute
/// is registered, so the Python layer keeps emitting its clear TypeError.
/// The SFINAE gate also prevents the unsupported cell loop from being
/// instantiated.
template <class H>
typename std::enable_if<bh::detail::has_operator_rsub<H, H>::value, void>::type
register_isub(py::class_<H>& cls) {
    cls.def("__isub__",
            [](H& self, const H& other) -> H& { return isub(self, other); });
}

template <class H>
typename std::enable_if<!bh::detail::has_operator_rsub<H, H>::value, void>::type
register_isub(py::class_<H>&) {}

} // namespace bulk_ops
} // namespace bh_python
