#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <cstdint>

namespace py = pybind11;

namespace {

using Ranks = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

struct MannWhitney {
    using State = long long;
    Ranks ranks;

    MannWhitney(py::dict params, int N) : ranks(params["ranks"].cast<Ranks>()) {
        if (ranks.ndim() != 1 || ranks.size() != N) {
            throw py::value_error("inconsistent rank vector");
        }
    }

    State build_state(py::dict state) const {
        return state["sum"].cast<long long>();
    }

    void apply_swap(State& sum, int zero, int one) const {
        const auto* r = ranks.data();
        sum += r[zero] - r[one];
    }

    long long current_score(State sum) const {
        return sum;
    }
};

}  // namespace

PYBIND11_MODULE(_mannwhitneyu_adapter, m) {
    m.doc() = "Mann-Whitney U adapter for hamstest-native";
    hamstest_native::bind_adapter_module<MannWhitney>(m);
}
