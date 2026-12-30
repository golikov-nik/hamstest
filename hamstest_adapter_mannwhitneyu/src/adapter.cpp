#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <cstdint>

namespace py = pybind11;

namespace {

using Ranks = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

struct MannWhitneyUParams {
    long long current_sum;
    Ranks owner;
    const int64_t* ranks;
};

void* build_params(PyObject* state, int N) {
    auto dict = py::reinterpret_borrow<py::dict>(py::handle(state));
    auto ranks = dict["ranks"].cast<Ranks>();
    if (ranks.ndim() != 1 || ranks.size() != N) {
        throw py::value_error("inconsistent rank vector");
    }
    // A level shares a read-only snapshot. Standalone batches may receive
    // writable inputs, so take a private copy before releasing the GIL.
    if (ranks.writeable() || !ranks.owndata()) {
        ranks = ranks.attr("copy")().cast<Ranks>();
    }
    const auto sum = dict.contains("sum") ? dict["sum"].cast<long long>() : 0;
    return new MannWhitneyUParams{sum, ranks, ranks.data()};
}

void destroy_params(void* params) {
    delete static_cast<MannWhitneyUParams*>(params);
}

long long score_from_value(const void* params, const int* value, int N) {
    const auto* mwu = static_cast<const MannWhitneyUParams*>(params);
    long long score = 0;
    for (int i = 0; i < N; ++i) {
        if (value[i]) {
            score += mwu->ranks[static_cast<size_t>(i)];
        }
    }
    return score;
}

bool apply_swap(void* params, int zero_index, int one_index) {
    auto* mwu = static_cast<MannWhitneyUParams*>(params);
    mwu->current_sum += mwu->ranks[static_cast<size_t>(zero_index)]
        - mwu->ranks[static_cast<size_t>(one_index)];
    return true;
}

long long current_score(const void* params) {
    return static_cast<const MannWhitneyUParams*>(params)->current_sum;
}

hamstest_native::adapter_v1 adapter {
    build_params,
    destroy_params,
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
