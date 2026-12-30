#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

struct KSParams {
    int alternative;
    int N;
    int n;

    bool tracks_ones() const {
        return n <= N - n;
    }
};

struct KSState {
#ifdef HAMSTEST_ADAPTER_V2
    const KSParams& test;
#else
    KSParams test;
#endif
    std::vector<int> positions;
};

KSParams read_params(PyObject* params, int N) {
    auto dict = py::reinterpret_borrow<py::dict>(params);
    const int alternative = dict.contains("alt") ? dict["alt"].cast<int>() : 1;
    if (alternative != 1 && alternative != -1) {
        throw py::value_error("KS alternative must be 'greater' or 'less'");
    }
    const int n = dict["n"].cast<int>();
    if (n < 0 || n > N || dict["m"].cast<int>() != N - n) {
        throw py::value_error("inconsistent KS group sizes");
    }
    return {alternative, N, n};
}

void* build_state(const void* test, PyObject* state, int N) {
    const auto& ks = *static_cast<const KSParams*>(test);
    auto dict = py::reinterpret_borrow<py::dict>(state);
    auto value = dict["value"].cast<py::array_t<int>>();
    const auto bits = value.unchecked<1>();
    if (bits.shape(0) != N) {
        throw py::value_error("KS state has inconsistent length");
    }
    const int tracked_bit = ks.tracks_ones() ? 1 : 0;
    const auto k = static_cast<size_t>(std::min(ks.n, N - ks.n));
    std::vector<int> positions;
    positions.reserve(k);
    for (int i = 0; i < N; ++i) {
        if (bits(i) != 0 && bits(i) != 1) {
            throw py::value_error("KS state must contain only zeros and ones");
        }
        if (bits(i) == tracked_bit) {
            positions.push_back(i);
        }
    }
    if (positions.size() != k) {
        throw py::value_error("KS state does not match group sizes");
    }
    return new KSState{ks, std::move(positions)};
}

long long score_from_value(const void* params, const int* value, int N) {
    const auto& ks = static_cast<const KSState*>(params)->test;
    const long long scale = ks.N;
    const long long offset = ks.n;
    long long prefix_sum = 0;
    long long max_prefix = 0;
    long long min_prefix = 0;

    for (int i = 0; i < N; ++i) {
        prefix_sum += static_cast<long long>(value[i]) * scale - offset;
        max_prefix = std::max(max_prefix, prefix_sum);
        min_prefix = std::min(min_prefix, prefix_sum);
    }

    return ks.alternative == 1 ? max_prefix : -min_prefix;
}

// Keep the positions sorted. The core reverses the indices to undo a rejected swap.
bool apply_swap(void* params, int zero_index, int one_index) {
    auto& ks = *static_cast<KSState*>(params);
    const int from = ks.test.tracks_ones() ? one_index : zero_index;
    const int to = ks.test.tracks_ones() ? zero_index : one_index;
    auto& pos = ks.positions;
    const auto old = std::lower_bound(pos.begin(), pos.end(), from);
    if (old == pos.end() || *old != from) {
        throw std::invalid_argument("KS state is inconsistent with positions");
    }
    if (to < from) {
        const auto next = std::lower_bound(pos.begin(), old, to);
        std::move_backward(next, old, old + 1);
        *next = to;
    } else {
        const auto next = std::lower_bound(old + 1, pos.end(), to);
        std::move(old + 1, next, old);
        *(next - 1) = to;
    }
    return true;
}

// For a prefix of length i containing j tracked bits, the sum is j*N - i*k.
// Its maximum occurs just after a tracked bit, its minimum just before one.
// Tracking zeros negates the original sum, exchanging the two alternatives.
template <typename Int>
Int extremum(const KSState& ks) {
    const Int size = ks.test.N;
    const Int k = static_cast<Int>(ks.positions.size());
    Int best = 0;
    if ((ks.test.alternative == 1) == ks.test.tracks_ones()) {
        for (Int j = 0; j < k; ++j) {
            best = std::max(best, (j + 1) * size - (ks.positions[j] + 1) * k);
        }
    } else {
        for (Int j = 0; j < k; ++j) {
            best = std::max(best, ks.positions[j] * k - j * size);
        }
    }
    return best;
}

long long current_score(const void* params) {
    const auto& ks = *static_cast<const KSState*>(params);
    const auto k = static_cast<long long>(ks.positions.size());
    if (ks.test.N * k <= std::numeric_limits<int>::max()) {
        return extremum<int>(ks);
    }
    return extremum<long long>(ks);
}

#ifdef HAMSTEST_ADAPTER_V2
hamstest_native::adapter_v2 adapter {
    [](PyObject* params, int N) -> void* { return new KSParams(read_params(params, N)); },
    [](void* test) { delete static_cast<KSParams*>(test); },
    build_state,
#else
// Source builds against older installed hamstest headers use the v1 ABI.
void* build_legacy(PyObject* state, int N) {
    auto params = py::reinterpret_borrow<py::dict>(state).attr("copy")().cast<py::dict>();
    auto value = params["value"].cast<py::array_t<int>>();
    const int n = value.attr("sum")().cast<int>();
    params["n"] = n;
    params["m"] = N - n;
    const auto test = read_params(params.ptr(), N);
    return build_state(&test, state, N);
}

hamstest_native::adapter_v1 adapter {
    build_legacy,
#endif
    [](void* state) { delete static_cast<KSState*>(state); },
    score_from_value,
    apply_swap,
    current_score,
    nullptr,
};

}  // namespace

PYBIND11_MODULE(_adapter, m) {
    m.doc() = "KS adapter for hamstest";
    hamstest_native::bind_adapter_module(m, adapter);
}
