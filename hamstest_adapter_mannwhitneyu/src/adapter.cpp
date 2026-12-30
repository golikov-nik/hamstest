#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <cstdint>

namespace py = pybind11;

namespace {

using Ranks = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

struct MWState {
    long long current_sum;
    const int64_t* ranks;
#ifndef HAMSTEST_ADAPTER_V2
    Ranks owner;
#endif
};

Ranks read_ranks(PyObject* params, int N) {
    auto dict = py::reinterpret_borrow<py::dict>(params);
    auto ranks = dict["ranks"].cast<Ranks>();
    if (ranks.ndim() != 1 || ranks.size() != N) {
        throw py::value_error("inconsistent rank vector");
    }
    return ranks;
}

long long read_sum(PyObject* state) {
    auto dict = py::reinterpret_borrow<py::dict>(state);
    return dict.contains("sum") ? dict["sum"].cast<long long>() : 0;
}

long long score_from_value(const void* params, const int* value, int N) {
    const auto* mwu = static_cast<const MWState*>(params);
    long long score = 0;
    for (int i = 0; i < N; ++i) {
        if (value[i]) {
            score += mwu->ranks[static_cast<size_t>(i)];
        }
    }
    return score;
}

bool apply_swap(void* params, int zero_index, int one_index) {
    auto* mwu = static_cast<MWState*>(params);
    mwu->current_sum += mwu->ranks[static_cast<size_t>(zero_index)]
        - mwu->ranks[static_cast<size_t>(one_index)];
    return true;
}

long long current_score(const void* params) {
    return static_cast<const MWState*>(params)->current_sum;
}

#ifdef HAMSTEST_ADAPTER_V2
hamstest_native::adapter_v2 adapter {
    // Keep one reference to the immutable array (or its contiguous conversion).
    [](PyObject* params, int N) -> void* { return new Ranks(read_ranks(params, N)); },
    [](void* test) { delete static_cast<Ranks*>(test); },
    [](const void* test, PyObject* state, int) -> void* {
        return new MWState{read_sum(state), static_cast<const Ranks*>(test)->data()};
    },
#else
// Source builds against older installed hamstest headers use the v1 ABI.
hamstest_native::adapter_v1 adapter {
    [](PyObject* state, int N) -> void* {
        auto ranks = read_ranks(state, N);
        return new MWState{read_sum(state), ranks.data(), ranks};
    },
#endif
    [](void* state) { delete static_cast<MWState*>(state); },
    score_from_value,
    apply_swap,
    current_score,
    nullptr,
};

}  // namespace

PYBIND11_MODULE(_mannwhitneyu_adapter, m) {
    m.doc() = "Mann-Whitney U adapter for hamstest-native";
    hamstest_native::bind_adapter_module(m, adapter);
}
