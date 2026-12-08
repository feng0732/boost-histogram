// Copyright 2018-2019 Hans Dembinski and Henry Schreiner
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <bh_python/pybind11.hpp>

#include <bh_python/axis.hpp>
#include <bh_python/kwargs.hpp>
#include <bh_python/overload.hpp>
#include <bh_python/vector_string_caster.hpp>

#include <boost/core/ignore_unused.hpp>
#include <boost/histogram/detail/accumulator_traits.hpp>
#include <boost/histogram/detail/axes.hpp>
#include <boost/histogram/detail/fill.hpp>
#include <boost/histogram/detail/static_if.hpp>
#include <boost/histogram/sample.hpp>
#include <boost/histogram/unsafe_access.hpp>
#include <boost/histogram/weight.hpp>
#include <boost/mp11.hpp>
#include <boost/variant2/variant.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace detail {

namespace mp11    = boost::mp11;
namespace variant = boost::variant2;

static_assert(
    mp11::mp_empty<mp11::mp_set_difference<
        mp11::mp_unique<mp11::mp_transform<bh::axis::traits::value_type, axis_variant>>,
        mp11::mp_list<double, int, std::string>>>::value,
    "supported value types are double, int, std::string; "
    "new axis was added with different value type");

template <class T>
struct c_array_t : py::array_t<T, py::array::c_style | py::array::forcecast> {
    using base_t = py::array_t<T, py::array::c_style | py::array::forcecast>;
    using base_t::base_t;
    using base_t::operator=;
    std::size_t size() const { return static_cast<std::size_t>(base_t::size()); }
};

// not actually a numpy array
template <>
struct c_array_t<std::string> : std::vector<std::string> {
    using base_t = std::vector<std::string>;
    using base_t::base_t;
    using base_t::operator=;

    // NOLINTNEXTLINE(google-explicit-constructor)
    c_array_t(base_t&& x)
        : base_t(std::move(x)) {}

    c_array_t& operator=(base_t&& x) {
        base_t::operator=(std::move(x));
        return *this;
    }
};

// for int, double
template <class T>
bool is_value(py::handle h) {
    if(py::isinstance<py::array>(h) && py::cast<py::array>(h).ndim() > 0)
        return false;
    return PyNumber_Check(h.ptr());
}

// for std::string
template <>
inline bool is_value<std::string>(py::handle h) {
    return py::isinstance<py::str>(h)
           || (py::isinstance<py::array>(h) && py::cast<py::array>(h).ndim() == 0);
}

template <class T>
decltype(auto) special_cast(py::handle x) {
    return py::cast<T>(x);
}

// allow conversion of dim 0 arrays
template <>
inline decltype(auto) special_cast<std::string>(py::handle x) {
    if(py::isinstance<py::array>(x))
        return py::cast<std::string>(py::cast<py::str>(x));
    return py::cast<std::string>(x);
}

// easier than specializing type_caster for c_array_t<std::string>
template <>
inline decltype(auto) special_cast<c_array_t<std::string>>(py::handle x) {
    using B = typename c_array_t<std::string>::base_t;
    return py::cast<B>(x);
}

// Validate that ``x`` is an integer numpy array whose values fit the C int
// axis value type. Wide dtypes (int64/uint32/uint64) get an explicit range
// check so values cannot silently truncate/wrap on a later cast. Returns the
// array as py::array; narrow dtypes need no per-element check.
inline py::array validated_int_array(py::handle x) {
    auto np    = py::module::import("numpy");
    auto arr   = py::cast<py::array>(x);
    auto dtype = arr.dtype();
    if(!(dtype.equal(np.attr("bool_")) || dtype.equal(np.attr("int8"))
         || dtype.equal(np.attr("int16")) || dtype.equal(np.attr("int32"))
         || dtype.equal(np.attr("int64")) || dtype.equal(np.attr("uint8"))
         || dtype.equal(np.attr("uint16")) || dtype.equal(np.attr("uint32"))
         || dtype.equal(np.attr("uint64"))))
        throw py::type_error(
            "Only integer arrays supported when targeting integer axes");

    if((dtype.equal(np.attr("int64")) || dtype.equal(np.attr("uint32"))
        || dtype.equal(np.attr("uint64")))
       && arr.size() > 0) {
        // Compare as arbitrary-precision Python ints; negative values handled.
        const py::object lo = py::int_(std::numeric_limits<int>::min());
        const py::object hi = py::int_(std::numeric_limits<int>::max());
        const py::object amin = np.attr("amin")(arr);
        const py::object amax = np.attr("amax")(arr);
        if(PyObject_RichCompareBool(amin.ptr(), lo.ptr(), Py_LT)
           || PyObject_RichCompareBool(amax.ptr(), hi.ptr(), Py_GT))
            throw std::overflow_error(
                "integer value outside the range of the axis value type (int32); "
                "values must satisfy -2147483648 <= value <= 2147483647");
    }
    return arr;
}

// Fast-path range validation over a raw wide-integer buffer. Avoids the
// numpy amin/amax round trip (~5 us for 1000 elements); a straight C++ scan
// is sub-microsecond and warms the cache for the fill loop that follows.
template <class T>
void assert_fits_int32(const T* ptr, std::size_t n) {
    constexpr bool is_signed = std::is_signed<T>::value;
    for(std::size_t i = 0; i < n; ++i) {
        if(is_signed) {
            if(static_cast<long long>(ptr[i])
                   < static_cast<long long>(std::numeric_limits<int>::min())
               || static_cast<long long>(ptr[i])
                      > static_cast<long long>(
                          std::numeric_limits<int>::max()))
                throw std::overflow_error(
                    "integer value outside the range of the axis value type "
                    "(int32); values must satisfy -2147483648 <= value <= "
                    "2147483647");
        } else {
            if(static_cast<unsigned long long>(ptr[i])
               > static_cast<unsigned long long>(
                   std::numeric_limits<int>::max()))
                throw std::overflow_error(
                    "integer value outside the range of the axis value type "
                    "(int32); values must satisfy -2147483648 <= value <= "
                    "2147483647");
        }
    }
}

// Make sure float arrays don't get cast to integers (-.5 rounds to 0!)
// and that integer values outside the range of C int do not silently
// wrap around when a wider integer dtype is force-cast to int32.
template <>
inline decltype(auto) special_cast<c_array_t<int>>(py::handle x) {
    validated_int_array(x);
    return py::cast<c_array_t<int>>(x);
}

// Produce a type error for passing float to int
template <>
inline decltype(auto) special_cast<int>(py::handle x) {
    try {
        return py::cast<int>(x);
    } catch(std::runtime_error&) {
        throw py::type_error(
            "Only integer values supported when targeting integer axes");
    }
}

using arg_t = variant::variant<c_array_t<double>,
                               double,
                               c_array_t<int>,
                               int,
                               c_array_t<std::string>,
                               std::string>;

using weight_t = variant::variant<variant::monostate, double, c_array_t<double>>;

// a sample is either a scalar (broadcast) or a 1D array
using sample_t = variant::variant<double, c_array_t<double>>;

inline auto get_vargs(const vector_axis_variant& axes, const py::args& args) {
    if(args.size() != axes.size())
        throw std::invalid_argument("Wrong number of args");

    auto vargs = bh::detail::make_stack_buffer<arg_t>(axes);

    bh::detail::for_each_axis(
        axes,
        [args_it = args.begin(), vargs_it = vargs.begin()](const auto& ax) mutable {
            using T = bh::axis::traits::value_type<std::decay_t<decltype(ax)>>;
            // T is one of: int, double, std::string

            const auto& x = *args_it++;
            auto& v       = *vargs_it++;

            if(is_value<T>(x)) {
                v = special_cast<T>(x);
            } else {
                if(py::isinstance<py::array>(x) && py::cast<py::array>(x).ndim() != 1)
                    throw std::invalid_argument("All arrays must be 1D");
                v = special_cast<c_array_t<T>>(x);
            }
        });

    return vargs;
}

inline auto get_weight(py::kwargs& kwargs) {
    // default constructed as monostate to indicate absence of weight
    variant::variant<variant::monostate, double, c_array_t<double>> weight;
    auto w = optional_arg(kwargs, "weight");
    if(!w.is_none()) {
        if(is_value<double>(w))
            weight = py::cast<double>(w);
        else
            weight = py::cast<c_array_t<double>>(w);
    }
    return weight;
}

inline auto get_sample(const py::handle& s) {
    sample_t sample;
    // a scalar sample is broadcast to match the other arguments, like a scalar
    // axis value or weight
    if(is_value<double>(s)) {
        sample = py::cast<double>(s);
    } else {
        auto sarray = py::cast<c_array_t<double>>(s);
        if(sarray.ndim() != 1)
            throw std::invalid_argument("Sample array must be 1D");
        sample = std::move(sarray);
    }
    return sample;
}

// for accumulators that accept a weight
template <class Histogram, class VArgs>
void fill_impl(bh::detail::accumulator_traits_holder<true>,
               Histogram& h,
               const VArgs& vargs,
               const weight_t& weight,
               py::kwargs& kwargs) {
    none_only_arg(kwargs, "sample");
    finalize_args(kwargs);

    // releasing gil here is safe, we don't manipulate refcounts
    const py::gil_scoped_release lock;
    variant::visit(
        overload([&h, &vargs](const variant::monostate&) { h.fill(vargs); },
                 [&h, &vargs](const auto& w) { h.fill(vargs, bh::weight(w)); }),
        weight);
}

// for accumulators that accept a weight and a double
template <class Histogram, class VArgs>
void fill_impl(bh::detail::accumulator_traits_holder<true, const double&>,
               Histogram& h,
               const VArgs& vargs,
               const weight_t& weight,
               py::kwargs& kwargs) {
    auto s = required_arg(kwargs, "sample");
    finalize_args(kwargs);
    auto sample = get_sample(s);

    // releasing gil here is safe, we don't manipulate refcounts
    const py::gil_scoped_release lock;
    variant::visit(
        [&h, &vargs, &weight](const auto& sval) {
            variant::visit(overload(
                               [&h, &vargs, &sval](const variant::monostate&) {
                                   h.fill(vargs, bh::sample(sval));
                               },
                               [&h, &vargs, &sval](const auto& w) {
                                   h.fill(vargs, bh::sample(sval), bh::weight(w));
                               }),
                           weight);
        },
        sample);
}

// for multi_cell
template <class Histogram, class VArgs>
void fill_impl(bh::detail::accumulator_traits_holder<false, const boost::span<double>&>,
               Histogram& h,
               const VArgs& vargs,
               const weight_t& weight,
               py::kwargs& kwargs) {
    boost::ignore_unused(weight);
    auto s = required_arg(kwargs, "sample");
    finalize_args(kwargs);
    auto sarray = py::cast<c_array_t<double>>(s);
    if(sarray.ndim() != 2)
        throw std::invalid_argument("Sample or weight array for MultiCell must be 2D");

    auto buf = sarray.request();
    // releasing gil here is safe, we don't manipulate refcounts
    const py::gil_scoped_release lock;
    const auto buf_shape0 = static_cast<std::size_t>(buf.shape[0]);
    const auto buf_shape1 = static_cast<std::size_t>(buf.shape[1]);
    auto* src             = static_cast<double*>(buf.ptr);
    std::vector<boost::span<double>> vec_s;
    vec_s.reserve(buf_shape0);
    for(std::size_t i = 0; i < buf_shape0; i++) {
        vec_s.emplace_back(src + (i * buf_shape1), buf_shape1);
    }
    h.fill(vargs, bh::sample(vec_s));
}

} // namespace detail

namespace fast_detail {
template <class Histogram>
bool try_fill_fast(Histogram& h, const py::args& args, py::kwargs& kwargs);
} // namespace fast_detail

template <class Histogram>
Histogram& fill(Histogram& self, const py::args& args, py::kwargs kwargs) {
    // Try the cheap fast path first; it returns false for anything outside
    // the optimized scalar / 1D-numeric-array cases, and we fall back to the
    // fully generic implementation.
    if(fast_detail::try_fill_fast(self, args, kwargs))
        return self;

    using value_type = typename Histogram::value_type;
    detail::fill_impl(bh::detail::accumulator_traits<value_type>{},
                      self,
                      detail::get_vargs(bh::unsafe_access::axes(self), args),
                      detail::get_weight(kwargs),
                      kwargs);
    return self;
}

namespace fast_detail {

// A scalar (non-array) Python number/string. 0-d numpy arrays count as scalars.
inline bool is_scalar_arg(py::handle h) {
    if(py::isinstance<py::array>(h))
        return py::cast<py::array>(h).ndim() == 0;
    return py::isinstance<py::str>(h) || PyNumber_Check(h.ptr());
}

// A 1D numpy array.
inline bool is_array_arg(py::handle h) {
    return py::isinstance<py::array>(h) && py::cast<py::array>(h).ndim() == 1;
}

// Convert one Python scalar to the native C++ value type of an axis. Mirrors the
// error contract of the generic path: floats passed to an int axis raise
// TypeError; out-of-range Python ints raise OverflowError from py::cast.
template <class T>
T cast_scalar(py::handle h) {
    if(py::isinstance<py::array>(h)) // 0-d array: unwrap the scalar element
        h = py::cast<py::array>(h).attr("item")();
    try {
        return py::cast<T>(h);
    } catch(std::runtime_error&) {
        throw py::type_error(
            "Only integer values supported when targeting integer axes");
    }
}

// Runtime check: does any axis of the histogram carry the growth option?
inline bool has_growing_axis(const vector_axis_variant& axes) {
    for(const auto& ax : axes) {
        bool growing = false;
        bh::axis::visit(
            [&growing](const auto& a) {
                using AX = std::decay_t<decltype(a)>;
                growing = bh::axis::traits::get_options<AX>::test(
                    bh::axis::option::growth);
            },
            ax);
        if(growing) return true;
    }
    return false;
}

// Runtime check: is every axis inclusive (has a bin for every index the axis
// can return, i.e. no value is silently dropped)?
inline bool all_axes_inclusive(const vector_axis_variant& axes) {
    for(const auto& ax : axes) {
        bool inclusive = false;
        bh::axis::visit(
            [&inclusive](const auto& a) {
                using AX = std::decay_t<decltype(a)>;
                inclusive = bh::axis::traits::is_inclusive<AX>::value;
            },
            ax);
        if(!inclusive) return false;
    }
    return true;
}

// Runtime check: does the (single) axis accept arithmetic values? String
// category axes are excluded from the numeric array fast path.
inline bool axis_is_numeric(const axis_variant& ax) {
    bool numeric = false;
    bh::axis::visit(
        [&numeric](const auto& a) {
            using T = bh::axis::traits::value_type<std::decay_t<decltype(a)>>;
            numeric = std::is_arithmetic<T>::value;
        },
        ax);
    return numeric;
}

// Increment one storage cell, matching the semantics of the generic fill path
// (unweighted: operator++; weighted: accumulator-specific weight handling).
// Only instantiated for accumulators that actually support the operation;
// profile accumulators (mean/weighted_mean) never reach the array fast path.
template <class Cell>
void increment_cell(Cell& cell, double weight, bool has_weight) {
    if(has_weight)
        bh::detail::fill_storage_element(cell, bh::weight(weight));
    else
        bh::detail::fill_storage_element(cell);
}

// Scalar fill without variant containers: compute the global storage index
// directly from each axis' runtime index, then increment one cell. This is
// the same arithmetic the generic fill performs, but without the
// static_vector/arg_t/variant-visit machinery that dominates scalar cost.
template <class Histogram>
bool fill_scalar_linear(Histogram& h,
                        const vector_axis_variant& axes,
                        const py::args& args,
                        double weight,
                        bool has_weight) {
    // Per-axis (index, extent, inclusive?) collected under the GIL. Rank is
    // bounded by BOOST_HISTOGRAM_DETAIL_AXES_LIMIT, so a fixed stack array is
    // safe and avoids any heap allocation on this hot path.
    constexpr std::size_t max_rank = 32;
    struct ax_idx {
        bh::axis::index_type idx;
        bh::axis::index_type extent;
        bool inclusive;
        bool underflow;
        bool overflow;
    };
    ax_idx collected[max_rank];
    const auto rank = axes.size();
    if(rank > max_rank)
        return false;

    for(std::size_t i = 0; i < rank; ++i) {
        bool ok = false;
        bh::axis::visit(
            [&](const auto& concrete) {
                using AX = std::decay_t<decltype(concrete)>;
                using AV = bh::axis::traits::value_type<AX>;
                bh::detail::static_if_c<std::is_arithmetic<AV>::value>(
                    [&](const auto& ax_) {
                        using T = AV;
                        const T v = cast_scalar<T>(args[i]);
                        collected[i].idx
                            = bh::axis::traits::index(ax_, v);
                        collected[i].extent
                            = bh::axis::traits::extent(ax_);
                        collected[i].inclusive
                            = bh::axis::traits::is_inclusive<AX>::value;
                        constexpr auto opts
                            = bh::axis::traits::get_options<AX>{}
                              & (bh::axis::option::underflow
                                 | bh::axis::option::overflow);
                        collected[i].underflow
                            = opts.test(bh::axis::option::underflow);
                        collected[i].overflow
                            = opts.test(bh::axis::option::overflow);
                        ok = true;
                    },
                    [](const auto&) {},
                    concrete);
            },
            axes[i]);
        if(!ok)
            return false; // string axis or other unsupported case: generic path
    }

    bool all_inclusive = true;
    for(std::size_t i = 0; i < rank; ++i)
        all_inclusive &= collected[i].inclusive;

    auto& storage = bh::unsafe_access::storage(h);
    const py::gil_scoped_release release;

    if(all_inclusive) {
        std::size_t global = bh::unsafe_access::offset(h);
        std::size_t stride = 1;
        for(std::size_t i = 0; i < rank; ++i) {
            // offset already accounts for underflow bins; index may be -1.
            global += static_cast<std::size_t>(collected[i].idx) * stride;
            stride *= static_cast<std::size_t>(collected[i].extent);
        }
        auto&& cell = storage[global];
        increment_cell(cell, weight, has_weight);
    } else {
        bh::detail::optional_index global{bh::unsafe_access::offset(h)};
        std::size_t stride = 1;
        for(std::size_t i = 0; i < rank; ++i) {
            const auto& c = collected[i];
            const bh::axis::index_type size
                = c.extent - static_cast<bh::axis::index_type>(c.underflow)
                  - static_cast<bh::axis::index_type>(c.overflow);
            const bool valid
                = (c.underflow || c.idx >= 0) && (c.overflow || c.idx < size);
            if(valid)
                global += static_cast<std::size_t>(c.idx) * stride;
            else
                global = bh::detail::invalid_index;
            stride *= static_cast<std::size_t>(c.extent);
        }
        if(bh::detail::is_valid(global)) {
            auto&& cell = storage[static_cast<std::size_t>(global)];
            increment_cell(cell, weight, has_weight);
        }
    }
    return true;
}

// The actual hot loop, in its own function template so that the
// numeric-only narrowing cast is never instantiated for string axes
// (the caller gates invocation behind static_if_c<is_arithmetic>).
template <class Histogram, class Axis, class Value>
void run_1d_fill_loop(Histogram& h,
                      const Axis& ax_,
                      const Value* ptr,
                      std::size_t n,
                      double weight,
                      bool has_weight) {
    using AV = bh::axis::traits::value_type<Axis>;
    auto& storage       = bh::unsafe_access::storage(h);
    const auto offset   = bh::unsafe_access::offset(h);
    if(has_weight) {
        const auto w = bh::weight(weight);
        for(std::size_t i = 0; i < n; ++i) {
            const AV v = static_cast<AV>(ptr[i]);
            const auto idx
                = offset
                  + static_cast<std::size_t>(
                      bh::axis::traits::index(ax_, v));
            bh::detail::fill_storage_element(storage[idx], w);
        }
    } else {
        for(std::size_t i = 0; i < n; ++i) {
            const AV v = static_cast<AV>(ptr[i]);
            const auto idx
                = offset
                  + static_cast<std::size_t>(
                      bh::axis::traits::index(ax_, v));
            bh::detail::fill_storage_element(storage[idx]);
        }
    }
}

// Tight 1D numeric array fill for an inclusive axis: direct index computation
// and storage increment, bypassing the generic variant/index-buffer machinery.
// static_if_c keeps the numeric body from being instantiated for string axes.
// The weight branch is hoisted out of the hot loop so each iteration is a
// straight-line index + increment, and each element is explicitly narrowed to
// the axis value type (wide int64/uint64 buffers were range-checked earlier).
template <class Histogram, class Value>
void fill_1d_array(Histogram& h,
                   const axis_variant& ax,
                   const Value* ptr,
                   std::size_t n,
                   double weight,
                   bool has_weight) {
    const py::gil_scoped_release release;
    bh::axis::visit(
        [&](const auto& concrete) {
            using AX = std::decay_t<decltype(concrete)>;
            using AV = bh::axis::traits::value_type<AX>;
            bh::detail::static_if_c<std::is_arithmetic<AV>::value>(
                [&](const auto& ax_) {
                    run_1d_fill_loop(h, ax_, ptr, n, weight, has_weight);
                },
                [](const auto&) {},
                concrete);
        },
        ax);
}

// Fast-path body. Only enabled for accumulators without sample arguments
// (count/weighted-sum storages); profile accumulators fall back via the
// false-tag overload below, since the fill calls here would not compile for
// them and must not even be instantiated.
template <class Histogram>
bool try_fill_fast_impl(std::true_type /*has_plain_fill*/,
                        Histogram& h,
                        const py::args& args,
                        py::kwargs& kwargs) {
    // Only weight/sample are valid fill kwargs; anything else must reach the
    // generic path so its finalize_args raises the usual TypeError.
    const std::size_t expected_kwargs
        = (kwargs.contains("weight") ? 1u : 0u)
          + (kwargs.contains("sample") ? 1u : 0u);
    if(kwargs.size() != expected_kwargs)
        return false;
    // sample= is only valid for profile-style accumulators; the generic
    // path owns that logic (including the MultiCell remapping).
    if(kwargs.contains("sample"))
        return false;
    // Array weights and any other kwargs are handled generically.
    const py::object wobj = kwargs.contains("weight") ? kwargs["weight"]
                                                       : py::object(py::none());
    const bool has_weight = !wobj.is_none();
    if(has_weight && !is_scalar_arg(wobj))
        return false;

    const auto& axes = bh::unsafe_access::axes(h);
    if(args.size() != axes.size() || args.size() == 0)
        return false;
    // Growing axes can reallocate storage mid-fill; keep the generic path.
    if(has_growing_axis(axes))
        return false;

    const bool all_scalar
        = std::all_of(args.begin(), args.end(), [](py::handle a) {
              return is_scalar_arg(a);
          });

    if(all_scalar) {
        // Direct linearization avoids the static_vector/arg_t/variant-visit
        // machinery that dominates the cost of filling one value. It returns
        // false for axes it cannot handle (e.g. string category), in which
        // case we fall back to the generic native fill below.
        const double w = has_weight ? py::cast<double>(wobj) : 0.0;
        if(fill_scalar_linear(h, axes, args, w, has_weight))
            return true;

        auto vargs = bh::detail::make_stack_buffer<detail::arg_t>(axes);
        for(std::size_t i = 0; i < axes.size(); ++i) {
            bh::axis::visit(
                [&](const auto& concrete) {
                    using T = bh::axis::traits::value_type<
                        std::decay_t<decltype(concrete)>>;
                    vargs[i] = cast_scalar<T>(args[i]);
                },
                axes[i]);
        }
        const py::gil_scoped_release release;
        if(has_weight)
            h.fill(vargs, bh::weight(w));
        else
            h.fill(vargs);
        return true;
    }

    // 1D histogram with a single 1D numeric array and an inclusive numeric
    // axis. String axes and non-inclusive axes use the generic path.
    if(axes.size() == 1 && is_array_arg(args[0]) && all_axes_inclusive(axes)
       && axis_is_numeric(axes[0])) {
        const py::array arr = py::cast<py::array>(args[0]);
        // Only numeric dtypes use the tight loop; anything else falls back.
        const auto kind = arr.dtype().kind();
        if(kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b')
            return false;
        const double w = has_weight ? py::cast<double>(wobj) : 0.0;

        // Dispatch on the *axis* value type, not the array dtype: an int
        // array passed to a double axis must be converted to double.
        enum class axis_kind { floating, integral };
        axis_kind ak = axis_kind::integral;
        bh::axis::visit(
            [&ak](const auto& concrete) {
                using AV = bh::axis::traits::value_type<
                    std::decay_t<decltype(concrete)>>;
                ak = std::is_floating_point<AV>::value
                         ? axis_kind::floating
                         : axis_kind::integral;
            },
            axes[0]);

        if(ak == axis_kind::floating) {
            // c_array_t<double> force-casts int/float arrays alike.
            auto a = detail::special_cast<detail::c_array_t<double>>(args[0]);
            fill_1d_array(h, axes[0], a.data(), a.size(), w, has_weight);
            return true;
        }

        // Integral axis. Identify the dtype via cheap C++ accessors
        // (kind/itemsize, no numpy attribute round trips) and validate wide
        // values with a native scan, then read the original buffer directly
        // so no element-wise int32 copy occurs.
        const py::array iarr = py::cast<py::array>(args[0]);
        const auto dt        = iarr.dtype();
        const char dt_kind   = dt.kind();
        const int esize      = dt.itemsize();
        const bool is_integer_dtype
            = dt_kind == 'b'
              || ((dt_kind == 'i' || dt_kind == 'u')
                  && (esize == 1 || esize == 2 || esize == 4 || esize == 8));
        if(!is_integer_dtype)
            return false; // let the generic path raise the TypeError
        const std::size_t n = static_cast<std::size_t>(iarr.size());
        if(dt_kind == 'i' && esize == 8) {
            const auto* p = static_cast<const std::int64_t*>(iarr.data());
            detail::assert_fits_int32(p, n);
            fill_1d_array(h, axes[0], p, n, w, has_weight);
        } else if(dt_kind == 'u' && esize == 8) {
            const auto* p = static_cast<const std::uint64_t*>(iarr.data());
            detail::assert_fits_int32(p, n);
            fill_1d_array(h, axes[0], p, n, w, has_weight);
        } else if(dt_kind == 'u' && esize == 4) {
            const auto* p = static_cast<const std::uint32_t*>(iarr.data());
            detail::assert_fits_int32(p, n);
            fill_1d_array(h, axes[0], p, n, w, has_weight);
        } else {
            // Narrow dtypes (bool/int8/int16/int32/uint8/uint16): the int32
            // forcecast is cheap and needs no per-element conversion.
            auto a = py::cast<detail::c_array_t<int>>(args[0]);
            fill_1d_array(h, axes[0], a.data(), a.size(), w, has_weight);
        }
        return true;
    }

    return false;
}

// Profile accumulators (mean/weighted_mean/multi_cell): always generic.
template <class Histogram>
bool try_fill_fast_impl(std::false_type,
                        Histogram&,
                        const py::args&,
                        py::kwargs&) {
    return false;
}

// Returns true when the fast path handled the call, false when the caller must
// fall back to the generic implementation. Any error raised on the fast path
// propagates normally.
template <class Histogram>
bool try_fill_fast(Histogram& h, const py::args& args, py::kwargs& kwargs) {
    using acc_traits
        = bh::detail::accumulator_traits<typename Histogram::value_type>;
    using has_plain_fill = std::integral_constant<
        bool,
        std::tuple_size<typename acc_traits::args>::value == 0>;
    return try_fill_fast_impl(has_plain_fill{}, h, args, kwargs);
}

} // namespace fast_detail

// Fast entry point registered as ``_fill_fast``. Returns True when the call was
// handled here, otherwise the Python wrapper calls the generic ``fill``.
template <class Histogram>
bool fill_fast(Histogram& self, const py::args& args, py::kwargs kwargs) {
    return fast_detail::try_fill_fast(self, args, kwargs);
}

