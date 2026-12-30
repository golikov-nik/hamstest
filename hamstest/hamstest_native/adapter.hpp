#pragma once

#include <Python.h>
#include <pybind11/pybind11.h>

namespace hamstest_native {

// A test outlives all its states. Only the states are mutated during sweeps.
struct Adapter {
    void* (*build_test)(PyObject* params, int size);
    void (*destroy_test)(void* test);
    void* (*build_state)(const void* test, PyObject* state, int size);
    void (*destroy_state)(void* state);
    long long (*score_from_value)(const void* state, const int* value, int size);
    bool (*apply_swap)(void* state, int zero, int one);
    long long (*current_score)(const void* state);
    bool (*check_ge_bound)(const void* state, const int* value, int size, long long bound);
};

inline constexpr const char* capsule_name = "hamstest_native.adapter";

inline void bind_adapter_module(pybind11::module_& module, Adapter& adapter) {
    module.def("make_adapter_capsule", [&adapter]() {
        return pybind11::capsule(static_cast<void*>(&adapter), capsule_name);
    });
}

}  // namespace hamstest_native
