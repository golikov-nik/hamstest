#pragma once

#include <Python.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace hamstest_native {
namespace detail {

struct Batch {
    int* zeros;
    int* ones;
    uint64_t& hash;
    size_t n;
    const uint32_t* zero_choices;
    const uint32_t* one_choices;
    size_t iters;
    const uint64_t* hashes;
    long long bound_score;
    uint64_t bound_hash;

    template <class Test>
    int run(const Test& test, typename Test::State& state) const {
        int successes = 0;
        for (size_t step = 0; step < iters; ++step) {
            if (static_cast<size_t>(one_choices[step]) == n) {
                ++successes;
                continue;
            }

            int& zero = zeros[zero_choices[step]];
            int& one = ones[one_choices[step]];
            test.apply_swap(state, zero, one);
            const auto score = test.current_score(state);
            if (score >= bound_score) {
                const uint64_t proposed_hash = hash ^ hashes[zero] ^ hashes[one];
                if (score > bound_score || proposed_hash > bound_hash) {
                    std::swap(zero, one);
                    hash = proposed_hash;
                    ++successes;
                    continue;
                }
            }
            test.apply_swap(state, one, zero);
        }
        return successes;
    }
};

// A test outlives all its states. Only the states are mutated during sweeps.
struct Adapter {
    void* (*build_test)(PyObject* params, int size);
    void (*destroy_test)(void* test);
    void* (*build_state)(const void* test, PyObject* state);
    void (*destroy_state)(void* state);
    int (*run_batch)(void* state, const Batch& batch);
    long long (*current_score)(const void* state);
};

inline constexpr const char* capsule_name = "hamstest_native.typed_adapter";

}  // namespace detail

template <class Test>
void bind_adapter_module(pybind11::module_& module) {
    struct Particle {
        const Test& test;
        typename Test::State state;
    };
    static detail::Adapter adapter{
        [](PyObject* params, int n) -> void* {
            return new Test(pybind11::reinterpret_borrow<pybind11::dict>(params), n);
        },
        [](void* test) { delete static_cast<Test*>(test); },
        [](const void* raw, PyObject* value) -> void* {
            const auto& test = *static_cast<const Test*>(raw);
            auto dict = pybind11::reinterpret_borrow<pybind11::dict>(value);
            return new Particle{test, test.build_state(dict)};
        },
        [](void* state) { delete static_cast<Particle*>(state); },
        [](void* raw, const detail::Batch& batch) {
            auto& particle = *static_cast<Particle*>(raw);
            // A local scalar can stay in a register. Moving a vector transfers its buffer.
            auto state = std::move(particle.state);
            const int accepted = batch.run(particle.test, state);
            particle.state = std::move(state);
            return accepted;
        },
        [](const void* raw) -> long long {
            const auto& particle = *static_cast<const Particle*>(raw);
            return particle.test.current_score(particle.state);
        },
    };
    module.def("make_adapter_capsule", []() {
        return pybind11::capsule(static_cast<void*>(&adapter), detail::capsule_name);
    });
}

}  // namespace hamstest_native
