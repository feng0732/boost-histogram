// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <boost/core/nvp.hpp>
#include <boost/histogram/axis.hpp>
#include <boost/histogram/axis/variant.hpp>
#include <boost/histogram/detail/axes.hpp>
#include <boost/histogram/histogram.hpp>
#include <boost/histogram/storage_adaptor.hpp>
#include <boost/histogram/unsafe_access.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define BHP_FAST_COMPARE_SSE2
#include <emmintrin.h>
#endif

// Comparison helpers for large histograms.
//
// The default comparison operators of Boost.Histogram are correct, but they
// compare element by element through a function object that the compiler
// cannot vectorize, and the bindings used to convert the "other" object by
// value, which copied its whole storage or axis before comparing. These
// helpers compare the object in place (no copies) and use a vectorized
// exact-equality loop for doubles. The meaning of == is unchanged: two
// elements are equal exactly when `a == b` holds, so NaN never compares equal
// to anything (including NaN), while infinities and signed zeros compare as
// usual.
namespace fast_compare {

namespace detail {

inline bool double_array_equal(const double* a, const double* b, std::size_t n) {
    std::size_t i = 0;
#ifdef BHP_FAST_COMPARE_SSE2
    // Four independent AND-accumulators of lane-wise equality masks. The loop
    // is branch-free, so unequal input costs the same as equal input and does
    // not mispredict.
    const __m128i ones = _mm_set1_epi32(-1);
    __m128d acc0       = _mm_castsi128_pd(ones);
    __m128d acc1       = acc0;
    __m128d acc2       = acc0;
    __m128d acc3       = acc0;
    for(; i + 16 <= n; i += 16) {
        acc0 = _mm_and_pd(acc0, _mm_cmpeq_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        acc1 = _mm_and_pd(
            acc1, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 2), _mm_loadu_pd(b + i + 2)));
        acc2 = _mm_and_pd(
            acc2, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 4), _mm_loadu_pd(b + i + 4)));
        acc3 = _mm_and_pd(
            acc3, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 6), _mm_loadu_pd(b + i + 6)));
        acc0 = _mm_and_pd(
            acc0, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 8), _mm_loadu_pd(b + i + 8)));
        acc1 = _mm_and_pd(
            acc1, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 10), _mm_loadu_pd(b + i + 10)));
        acc2 = _mm_and_pd(
            acc2, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 12), _mm_loadu_pd(b + i + 12)));
        acc3 = _mm_and_pd(
            acc3, _mm_cmpeq_pd(_mm_loadu_pd(a + i + 14), _mm_loadu_pd(b + i + 14)));
    }
    acc0 = _mm_and_pd(_mm_and_pd(acc0, acc1), _mm_and_pd(acc2, acc3));
    // Both lanes set means every compared pair was equal.
    if(_mm_movemask_pd(acc0) != 3)
        return false;
#endif
    for(; i < n; ++i) {
        if(!(a[i] == b[i]))
            return false;
    }
    return true;
}

/// Element-wise exact equality; vectorized for doubles.
template <class T>
bool array_equal(const T* a, const T* b, std::size_t n, std::true_type) {
    return double_array_equal(
        reinterpret_cast<const double*>(a), reinterpret_cast<const double*>(b), n);
}

template <class T>
bool array_equal(const T* a, const T* b, std::size_t n, std::false_type) {
    return std::equal(a, a + n, b);
}

template <class T>
bool array_equal(const T* a, const T* b, std::size_t n) {
    return array_equal(a, b, n, std::is_same<T, double>{});
}

/// Capture the location of the bin-edge vector of an axis without copying it.
///
/// Boost.Histogram offers no accessor for the underlying edge storage, but the
/// serialization interface exposes it. This archive ignores everything except
/// the first vector it is handed, recording only its address and length.
struct edge_capture {
    const void* data = nullptr;
    std::size_t size = 0;
    bool found       = false;

    template <class T>
    edge_capture& operator&(boost::nvp<T> item) {
        return operator<<(item.const_value());
    }

    template <class T>
    edge_capture& operator<<(const T&) {
        return *this;
    }

    template <class T, class A>
    edge_capture& operator<<(const std::vector<T, A>& v) {
        if(!found) {
            data  = static_cast<const void*>(v.data());
            size  = v.size();
            found = true;
        }
        return *this;
    }
};

} // namespace detail

/// Equality for a single axis of one concrete type; the library's operator.
template <class A>
bool axis_equal(const A& a, const A& b) {
    return a == b;
}

/// Fast equality for variable axes: compare the edge vector as a flat array
/// and then metadata, exactly as `variable::operator==` does. Compared with
/// the library operator this avoids the per-edge `interval_view` construction
/// and vectorizes the edge comparison.
template <class V, class M, class O, class Al>
bool axis_equal(const bh::axis::variable<V, M, O, Al>& a,
                const bh::axis::variable<V, M, O, Al>& b) {
    if(a.size() != b.size())
        return false;

    detail::edge_capture ca;
    detail::edge_capture cb;
    // Serialization saves the edge vector as its first field. Saving does not
    // modify the axis; Boost.Histogram itself const_casts for the same reason.
    const_cast<bh::axis::variable<V, M, O, Al>&>(a).serialize(ca, 0u);
    const_cast<bh::axis::variable<V, M, O, Al>&>(b).serialize(cb, 0u);

    if(ca.size != cb.size)
        return false;

    if(!detail::array_equal(
           static_cast<const V*>(ca.data), static_cast<const V*>(cb.data), ca.size))
        return false;

    return bh::detail::relaxed_equal{}(bh::axis::traits::metadata(a),
                                       bh::axis::traits::metadata(b));
}

namespace detail {

template <class A, class B>
bool dispatch_axis_equal(const A& a, const B& b, std::true_type) {
    return axis_equal(a, b);
}

template <class A, class B>
bool dispatch_axis_equal(const A&, const B&, std::false_type) {
    return false;
}

} // namespace detail

/// Fast equality of axis variants (the element type used inside histograms).
template <class... Us>
bool axis_equal(const bh::axis::variant<Us...>& a, const bh::axis::variant<Us...>& b) {
    bool result = false;
    bh::axis::visit(
        [&](const auto& ua) {
            using A = std::decay_t<decltype(ua)>;
            bh::axis::visit(
                [&](const auto& ub) {
                    using B = std::decay_t<decltype(ub)>;
                    result  = detail::dispatch_axis_equal(ua, ub, std::is_same<A, B>{});
                },
                b);
        },
        a);
    return result;
}

/// Fast equality of axis containers; other containers use the library check.
template <class Axes>
bool axes_equal(const Axes& a, const Axes& b) {
    return bh::detail::axes_equal(a, b);
}

template <class... Us>
bool axes_equal(const std::vector<bh::axis::variant<Us...>>& a,
                const std::vector<bh::axis::variant<Us...>>& b) {
    if(a.size() != b.size())
        return false;
    for(std::size_t i = 0; i < a.size(); ++i)
        if(!axis_equal(a[i], b[i]))
            return false;
    return true;
}

/// Fast equality of storages; storage types without a contiguous buffer use
/// the library check.
template <class S>
bool storage_equal(const S& a, const S& b) {
    return a == b;
}

template <class T, class A>
bool storage_equal(const bh::storage_adaptor<std::vector<T, A>>& a,
                   const bh::storage_adaptor<std::vector<T, A>>& b) {
    if(a.size() != b.size())
        return false;
    return detail::array_equal(a.data(), b.data(), a.size());
}

/// Fast equality of histograms; mirrors histogram::operator== but compares in
/// place and vectorizes the storage comparison.
template <class A, class S>
bool histogram_equal(const bh::histogram<A, S>& a, const bh::histogram<A, S>& b) {
    return bh::unsafe_access::offset(a) == bh::unsafe_access::offset(b)
           && a.rank() == b.rank()
           && axes_equal(bh::unsafe_access::axes(a), bh::unsafe_access::axes(b))
           && storage_equal(bh::unsafe_access::storage(a),
                            bh::unsafe_access::storage(b));
}

} // namespace fast_compare
