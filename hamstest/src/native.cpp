#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pcg_random.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hamstest_native/adapter.hpp"

namespace py = pybind11;

namespace {

using hamstest_native::detail::Adapter;
using Positions = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Hashes = py::array_t<uint64_t, py::array::c_style | py::array::forcecast>;
using Input = std::tuple<Positions, Positions, uint64_t, py::dict>;

std::unordered_map<std::string, Adapter> g_adapters;

Adapter find_adapter(const std::string& kind) {
    const auto adapter = g_adapters.find(kind);
    if (adapter == g_adapters.end()) {
        throw std::runtime_error("No adapter registered for kind: " + kind);
    }
    return adapter->second;
}

template <typename T, int Flags>
std::vector<T> copy_array(py::array_t<T, Flags> array) {
    const auto view = array.template unchecked<1>();
    std::vector<T> values(static_cast<size_t>(view.shape(0)));
    for (py::ssize_t i = 0; i < view.shape(0); ++i) {
        values[static_cast<size_t>(i)] = view(i);
    }
    return values;
}

template <typename T, int Flags>
void write_array(py::array_t<T, Flags> array, const std::vector<T>& values) {
    auto view = array.template mutable_unchecked<1>();
    if (view.shape(0) != static_cast<py::ssize_t>(values.size())) {
        throw py::value_error("particle size changed during perturbation");
    }
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(values.size()); ++i) {
        view(i) = values[static_cast<size_t>(i)];
    }
}

using Owned = std::unique_ptr<void, void (*)(void*)>;

// An estimator reuses this test across estimates. Each particle borrows it
// only while the level is running, including while the GIL is released.
class NativeTest {
public:
    NativeTest(const std::string& kind, py::dict params, int size)
        : adapter(find_adapter(kind)), size(size),
          test_(adapter.build_test(params.ptr(), size), adapter.destroy_test) {}

    Owned build_state(py::dict state, int length) const {
        if (length != size) {
            throw py::value_error("particle size does not match test");
        }
        return {adapter.build_state(test_.get(), state.ptr()), adapter.destroy_state};
    }

    const Adapter adapter;
    const int size;

private:
    Owned test_;
};

// Keep the mutable state across all sweeps of a level. Destroy it only
// after reacquiring the GIL, before releasing the shared test.
class Particle {
public:
    Particle(const NativeTest& test, Positions zeros, Positions ones, uint64_t hash, py::dict state)
        : adapter_(test.adapter),
          zeros_(copy_array(zeros)),
          ones_(copy_array(ones)),
          hash_(hash),
          state_(test.build_state(state, static_cast<int>(zeros_.size() + ones_.size()))) {
        const size_t size = zeros_.size() + ones_.size();
        auto invalid = [size](int i) { return static_cast<size_t>(i) >= size; };
        if (std::any_of(zeros_.begin(), zeros_.end(), invalid) ||
            std::any_of(ones_.begin(), ones_.end(), invalid)) {
            throw py::value_error("particle position out of range");
        }
    }

    int run(
        const std::vector<uint32_t>& zero_choices,
        const std::vector<uint32_t>& one_choices,
        const std::vector<uint64_t>& hashes,
        long long bound_score,
        uint64_t bound_hash
    ) {
        return adapter_.run_batch(
            state_.get(),
            {
                zeros_.data(), ones_.data(), hash_, ones_.size(),
                zero_choices.data(), one_choices.data(), zero_choices.size(),
                hashes.data(), bound_score, bound_hash,
            }
        );
    }

    std::pair<uint64_t, long long> finish(Positions zeros, Positions ones) const {
        const auto score = adapter_.current_score(state_.get());
        write_array(zeros, zeros_);
        write_array(ones, ones_);
        return {hash_, score};
    }

private:
    const Adapter& adapter_;
    std::vector<int> zeros_, ones_;
    uint64_t hash_;
    Owned state_;
};

void draw_indices(pcg32& rng, uint32_t* out, size_t count, uint32_t high) {
    std::generate_n(out, count, [&] { return rng(high); });
}

py::array_t<uint32_t> integers(pcg32& rng, uint32_t high, py::ssize_t count) {
    if (high == 0 || count < 0) {
        throw py::value_error("expected a positive upper bound and a nonnegative count");
    }
    py::array_t<uint32_t> result(count);
    draw_indices(rng, result.mutable_data(), count, high);
    return result;
}

py::tuple perturbate(
    const NativeTest& test,
    const std::vector<Input>& inputs,
    Hashes hashes_arr,
    std::pair<long long, uint64_t> bound,
    int iters,
    int64_t need_accepted,
    pcg32& rng
) {
    const auto hashes = copy_array(hashes_arr);
    if (inputs.empty() || iters <= 0 || need_accepted <= 0 ||
        hashes.size() > std::numeric_limits<int>::max()) {
        throw py::value_error("invalid perturbation dimensions");
    }
    const auto m = std::get<0>(inputs.front()).size();
    const auto n = std::get<1>(inputs.front()).size();
    if (m == 0 || n == 0 || m + n != static_cast<py::ssize_t>(hashes.size())) {
        throw py::value_error("inconsistent group sizes");
    }

    std::vector<Particle> particles;
    particles.reserve(inputs.size());
    for (const auto& [zeros, ones, hash, state] : inputs) {
        if (zeros.size() != m || ones.size() != n || !zeros.writeable() || !ones.writeable()) {
            throw py::value_error("inconsistent or read-only particle positions");
        }
        particles.emplace_back(test, zeros, ones, hash, state);
    }

    int64_t accepted = 0;
    int64_t sweeps = 0;
    {
        py::gil_scoped_release release;
        std::vector<uint32_t> zeros(iters), ones(iters);
        auto sweep = [&]() {
            for (auto& particle : particles) {
                // Draw zeros first, then ones, including n as the no-op choice.
                draw_indices(rng, zeros.data(), iters, m);
                draw_indices(rng, ones.data(), iters, n + 1);
                accepted += particle.run(zeros, ones, hashes, bound.first, bound.second);
            }
        };
        while (accepted < need_accepted) {
            sweep();
            ++sweeps;
        }
        for (int64_t i = 0; i < sweeps; ++i) {
            sweep();
        }
    }

    py::list results;
    for (size_t i = 0; i < particles.size(); ++i) {
        results.append(particles[i].finish(std::get<0>(inputs[i]), std::get<1>(inputs[i])));
    }
    return py::make_tuple(accepted, 2 * sweeps * particles.size() * iters, results);
}

}  // namespace

void register_test(const std::string& name, py::capsule cap) {
    auto* adapter = static_cast<const Adapter*>(
        PyCapsule_GetPointer(cap.ptr(), hamstest_native::detail::capsule_name)
    );
    if (!adapter) {
        throw py::error_already_set();
    }
    g_adapters[name] = *adapter;
}

PYBIND11_MODULE(_hamstest_native, m) {
    m.doc() = "Permutation test native core with dynamic adapter registry";
    py::class_<pcg32>(m, "PCG32")
        .def(py::init<uint64_t, uint64_t>())
        .def("integers", &integers);
    py::class_<NativeTest>(m, "NativeTest")
        .def(py::init<const std::string&, py::dict, int>());
    m.def("perturbate", &perturbate);
    m.def("register_test", &register_test, py::arg("name"), py::arg("capsule"));
}
