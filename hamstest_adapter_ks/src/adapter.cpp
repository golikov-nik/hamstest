#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <hamstest_native/adapter.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

struct KS {
    using State = std::vector<int>;
    int alternative;
    int N;
    int n;

    KS(py::dict params, int size)
        : alternative(params["alt"].cast<int>()), N(size), n(params["n"].cast<int>()) {
        if (alternative != 1 && alternative != -1) {
            throw py::value_error("KS alternative must be 'greater' or 'less'");
        }
        if (n < 0 || n > N || params["m"].cast<int>() != N - n) {
            throw py::value_error("inconsistent KS group sizes");
        }
    }

    bool tracks_ones() const {
        return n <= N - n;
    }

    State build_state(py::dict dict) const {
        auto value = dict["value"].cast<py::array_t<int>>();
        const auto bits = value.unchecked<1>();
        if (bits.shape(0) != N) {
            throw py::value_error("KS state has inconsistent length");
        }
        const int tracked_bit = tracks_ones() ? 1 : 0;
        const auto k = static_cast<size_t>(std::min(n, N - n));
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
        return positions;
    }

    void apply_swap(State& pos, int zero_index, int one_index) const {
        const int from = tracks_ones() ? one_index : zero_index;
        const int to = tracks_ones() ? zero_index : one_index;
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
    }

    // For a prefix of length i containing j tracked bits, the sum is j*N - i*k.
    // Its maximum occurs just after a tracked bit, its minimum just before one.
    // Tracking zeros negates the original sum, exchanging the two alternatives.
    template <typename Int>
    Int extremum(const State& pos) const {
        const Int size = N;
        const Int k = static_cast<Int>(pos.size());
        Int best = 0;
        if ((alternative == 1) == tracks_ones()) {
            for (Int j = 0; j < k; ++j) {
                best = std::max(best, (j + 1) * size - (pos[j] + 1) * k);
            }
        } else {
            for (Int j = 0; j < k; ++j) {
                best = std::max(best, pos[j] * k - j * size);
            }
        }
        return best;
    }

    long long current_score(const State& pos) const {
        const auto k = static_cast<long long>(pos.size());
        if (N * k <= std::numeric_limits<int>::max()) {
            return extremum<int>(pos);
        }
        return extremum<long long>(pos);
    }
};

}  // namespace

PYBIND11_MODULE(_adapter, m) {
    m.doc() = "KS adapter for hamstest";
    hamstest_native::bind_adapter_module<KS>(m);
}
