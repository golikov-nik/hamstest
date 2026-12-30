#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <cstdint>
#include <utility>

namespace py = pybind11;

namespace {

using Ranks = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

struct MWState {
    long long current_sum;
    const int64_t* ranks;
};

void* build_test(PyObject* params, int N) {
    auto dict = py::reinterpret_borrow<py::dict>(params);
    auto ranks = dict["ranks"].cast<Ranks>();
    if (ranks.ndim() != 1 || ranks.size() != N) {
        throw py::value_error("inconsistent rank vector");
    }
    // Keep one reference to the immutable array or its contiguous conversion.
    return new Ranks(std::move(ranks));
}

void* build_state(const void* test, PyObject* state, int) {
    auto dict = py::reinterpret_borrow<py::dict>(state);
    return new MWState{dict["sum"].cast<long long>(), static_cast<const Ranks*>(test)->data()};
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

hamstest_native::Adapter adapter {
    build_test,
    [](void* test) { delete static_cast<Ranks*>(test); },
    build_state,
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
