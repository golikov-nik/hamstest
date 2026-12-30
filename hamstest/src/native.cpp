#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <numpy/random/distributions.h>

#include <algorithm>
#include <cstdint>
#include <deque>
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

struct Adapter : hamstest_native::adapter_v2 {
    hamstest_native::build_params_fn legacy_build = nullptr;
};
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

using Owned = std::unique_ptr<void, hamstest_native::destroy_params_fn>;

// An estimate holds one of these across levels. Each particle borrows it
// only while the level is running, including while the GIL is released.
class NativeTest {
public:
    NativeTest(const std::string& kind, py::dict params, int size)
        : adapter(find_adapter(kind)), size(size),
          test_(adapter.build_test ? adapter.build_test(params.ptr(), size) : nullptr,
                adapter.destroy_test) {
        if (adapter.legacy_build) {
            legacy_params_ = params;
        }
    }

    Owned build_state(py::dict state, int length) const {
        if (length != size) {
            throw py::value_error("particle size does not match test");
        }
        if (adapter.build_state) {
            return {adapter.build_state(test_.get(), state.ptr(), size), adapter.destroy_state};
        }
        // Installed v1 adapters expect a single dictionary.
        if (legacy_params_.size()) {
            state = legacy_params_ | state;
        }
        return {adapter.legacy_build ? adapter.legacy_build(state.ptr(), size) : nullptr,
                adapter.destroy_state};
    }

    const Adapter adapter;
    const int size;

private:
    Owned test_;
    py::dict legacy_params_;
};

long long current_score(
    const Adapter& adapter,
    const void* params,
    const std::vector<int>& value
) {
    if (adapter.current_score) {
        return adapter.current_score(params);
    }
    if (!adapter.score_from_value) {
        throw std::runtime_error("adapter missing score_from_value");
    }
    return adapter.score_from_value(params, value.data(), static_cast<int>(value.size()));
}

bool score_hash_exceeds_bound(
    const Adapter& adapter,
    void* params,
    const std::vector<int>& value,
    long long bound_score,
    uint64_t bound_hash,
    uint64_t current_hash
) {
    if (adapter.current_score || !adapter.check_ge_bound) {
        const long long score = current_score(adapter, params, value);
        return score > bound_score || (score == bound_score && current_hash > bound_hash);
    }

    if (current_hash <= bound_hash && bound_score == std::numeric_limits<long long>::max()) {
        return false;
    }
    const long long score_to_reach = current_hash > bound_hash
        ? bound_score
        : bound_score + 1;
    return adapter.check_ge_bound(
        params,
        value.data(),
        static_cast<int>(value.size()),
        score_to_reach
    );
}

// Keep the mutable state across all sweeps of a level. Destroy it only
// after reacquiring the GIL, before releasing the shared test.
class Particle {
public:
    Particle(const NativeTest& test, Positions zeros, Positions ones, uint64_t hash, py::dict state)
        : adapter_(test.adapter),
          zeros_(copy_array(zeros)),
          ones_(copy_array(ones)),
          hash_(hash),
          params_(test.build_state(state, static_cast<int>(zeros_.size() + ones_.size()))) {
        const size_t size = zeros_.size() + ones_.size();
        auto invalid = [size](int i) { return static_cast<size_t>(i) >= size; };
        if (std::any_of(zeros_.begin(), zeros_.end(), invalid) ||
            std::any_of(ones_.begin(), ones_.end(), invalid)) {
            throw py::value_error("particle position out of range");
        }
        if (!adapter_.current_score) {
            value_.resize(size);
            for (int index : ones_) {
                value_[index] = 1;
            }
        }
    }

    template <typename Index>
    int run(
        const std::vector<Index>& zero_choices,
        const std::vector<Index>& one_choices,
        size_t count,
        const std::vector<uint64_t>& hashes,
        long long bound_score,
        uint64_t bound_hash
    ) {
        int successes = 0;
        for (size_t step = 0; step < count; ++step) {
            if (static_cast<size_t>(one_choices[step]) == ones_.size()) {
                ++successes;
                continue;
            }

            int& zero = zeros_[zero_choices[step]];
            int& one = ones_[one_choices[step]];
            const uint64_t proposed_hash = hash_ ^ hashes[zero] ^ hashes[one];
            if (!adapter_.current_score) {
                value_[zero] = 1;
                value_[one] = 0;
            }
            const bool updated = adapter_.apply_swap &&
                adapter_.apply_swap(params_.get(), zero, one);
            if (score_hash_exceeds_bound(
                    adapter_, params_.get(), value_, bound_score, bound_hash, proposed_hash
                )) {
                std::swap(zero, one);
                hash_ = proposed_hash;
                ++successes;
            } else {
                if (updated) {
                    adapter_.apply_swap(params_.get(), one, zero);
                }
                if (!adapter_.current_score) {
                    value_[zero] = 0;
                    value_[one] = 1;
                }
            }
        }
        return successes;
    }

    std::pair<uint64_t, long long> finish(Positions zeros, Positions ones) const {
        const auto score = current_score(adapter_, params_.get(), value_);
        write_array(zeros, zeros_);
        write_array(ones, ones_);
        return {hash_, score};
    }

private:
    const Adapter& adapter_;
    std::vector<int> zeros_, ones_, value_;
    uint64_t hash_;
    Owned params_;
};

py::tuple bitvector_iters(
    const NativeTest& test,
    Positions zero_pos_arr,
    Positions one_pos_arr,
    uint64_t current_hash,
    Hashes hashes_arr,
    long long bound_score,
    uint64_t bound_hash,
    int iters,
    Positions bits_zero_arr,
    Positions bits_one_arr,
    py::dict state,
    uint64_t /*seed unused*/
) {
    Particle particle(test, zero_pos_arr, one_pos_arr, current_hash, state);
    const auto zero_choices = copy_array(bits_zero_arr);
    const auto one_choices = copy_array(bits_one_arr);
    const auto hashes = copy_array(hashes_arr);
    const auto count = std::min<size_t>(
        std::max(iters, 0), std::min(zero_choices.size(), one_choices.size())
    );
    if (hashes_arr.size() != zero_pos_arr.size() + one_pos_arr.size()) {
        throw py::value_error("inconsistent hash count");
    }
    for (size_t i = 0; i < count; ++i) {
        if (zero_choices[i] < 0 || zero_choices[i] >= zero_pos_arr.size() ||
            one_choices[i] < 0 || one_choices[i] > one_pos_arr.size()) {
            throw py::value_error("swap choice out of range");
        }
    }
    int successes;
    {
        py::gil_scoped_release release;
        successes = particle.run(zero_choices, one_choices, count, hashes, bound_score, bound_hash);
    }
    const auto [hash, score] = particle.finish(zero_pos_arr, one_pos_arr);
    return py::make_tuple(successes, hash, score);
}

py::tuple perturbate(
    const NativeTest& test,
    const std::vector<Input>& inputs,
    Hashes hashes_arr,
    long long bound_score,
    uint64_t bound_hash,
    int iters,
    int64_t need_accepted,
    py::capsule bit_generator
) {
    auto* rng = static_cast<bitgen_t*>(PyCapsule_GetPointer(bit_generator.ptr(), "BitGenerator"));
    if (!rng) {
        throw py::error_already_set();
    }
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

    std::deque<Particle> particles;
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
                // NumPy uses inclusive ranges here. Preserve the two Generator.integers
                // draws per particle, including the no-op choice n.
                random_bounded_uint32_fill(rng, 0, m - 1, iters, false, zeros.data());
                random_bounded_uint32_fill(rng, 0, n, iters, false, ones.data());
                accepted += particle.run(zeros, ones, iters, hashes, bound_score, bound_hash);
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
    Adapter adapter{};
    if (PyCapsule_IsValid(cap.ptr(), hamstest_native::capsule_name_v2)) {
        const auto* v2 = static_cast<const hamstest_native::adapter_v2*>(cap.get_pointer());
        adapter = Adapter{*v2};
    } else if (PyCapsule_IsValid(cap.ptr(), hamstest_native::capsule_name)) {
        const auto* v1 = static_cast<const hamstest_native::adapter_v1*>(cap.get_pointer());
        adapter = Adapter{{nullptr, nullptr, nullptr, v1->destroy, v1->score_from_value,
                           v1->apply_swap, v1->current_score, v1->check_ge_bound}, v1->build};
    } else {
        throw std::runtime_error("Invalid adapter capsule name");
    }
    if (!adapter.score_from_value) {
        throw std::runtime_error("Adapter is missing score_from_value");
    }
    if (!adapter.destroy_test) {
        adapter.destroy_test = [](void*) {};
    }
    if (!adapter.destroy_state) {
        adapter.destroy_state = [](void*) {};
    }
    g_adapters[name] = adapter;
}

PYBIND11_MODULE(_hamstest_native, m) {
    m.doc() = "Permutation test native core with dynamic adapter registry";
    py::class_<NativeTest>(m, "NativeTest")
        .def(py::init<const std::string&, py::dict, int>());
    m.def(
        "bitvector_iters",
        &bitvector_iters,
        py::arg("test"),
        py::arg("zero_pos"),
        py::arg("one_pos"),
        py::arg("current_hash"),
        py::arg("hashes"),
        py::arg("bound_score"),
        py::arg("bound_hash"),
        py::arg("iters"),
        py::arg("bits_zero"),
        py::arg("bits_one"),
        py::arg("state"),
        py::arg("seed")
    );
    m.def("perturbate", &perturbate);
    m.def("register_test", &register_test, py::arg("name"), py::arg("capsule"));
}
