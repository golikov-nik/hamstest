# hamstest

`hamstest` estimates arbitrarily small p-values in two-sample permutation tests using hash-augmented adaptive multilevel splitting Monte Carlo.

## Installation

```bash
pip install hamstest
```

Install the optional plotting helpers used by the tutorial and paper notebooks with:

```bash
pip install "hamstest[plotting]"
```

Install the optional native C++ adapters for KS and Mann-Whitney U tests with:

```bash
pip install "hamstest[adapters]"
```

To check whether a native adapter is active while running the estimator, enable
debug logging:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
```

The adapter packages can also be installed individually:

```bash
pip install hamstest-adapter-ks
pip install hamstest-adapter-mannwhitneyu
```

The adapters are intentionally packaged like third-party extensions: they include headers from the installed `hamstest` package rather than from this source checkout. Installing them makes the built-in `KSTest` and `MannWhitneyUTest` implementations use the native fast path automatically.

For local development, use `--no-build-isolation` after installing `hamstest` and the build tools first:

```bash
pip install -e './hamstest[dev,plotting]'
pip install pybind11 wheel setuptools
pip install ./hamstest_adapter_ks --no-build-isolation --no-deps
pip install ./hamstest_adapter_mannwhitneyu --no-build-isolation --no-deps
```

When reinstalling an adapter after `hamstest` is already installed locally, use `--no-deps` too:

```bash
pip install pybind11 wheel setuptools
pip install ./hamstest_adapter_ks --no-build-isolation --no-deps --force-reinstall
pip install ./hamstest_adapter_mannwhitneyu --no-build-isolation --no-deps --force-reinstall
```

To start a new C++ adapter package:

```bash
hamstest-adapter-init my_hamstest_adapter --kind my_test
```

The generated `src/adapter.cpp` defines a test that sums the selected indices.
Replace its statistic with your own and register the class with
`hamstest_native::bind_adapter_module<Test>(m)`.

- The constructor receives `test.export_native_params()` (an empty dictionary by
  default) and the total number of elements. The estimator constructs the test
  on first use and shares it across all subsets and calls to `estimate()`.
- Define a movable `Test::State` for one subset. At the start of each level,
  `build_state` gets the dictionary from `subset.export_native_state()` and
  returns a new state for that subset.
- `apply_swap(state, zero, one)` adds the element at `zero` and removes the
  element at `one`. `current_score(state)` returns the integer statistic.
  Both methods run without the GIL. The library undoes rejected swaps by
  calling `apply_swap` with the indices reversed.
- At the end of the level, `subset.restore_native_state(one_pos, score)`
  updates the Python subset in place.

For example, Mann-Whitney U shares the rank array across all levels and exports
only the sum for each subset. Keep the ranks unchanged for the estimator's lifetime.
Use integer ranks. For tied ranks, multiply both the ranks and the target by
two to represent half-integers exactly. The test converts ranks to contiguous
int64 once at construction and reuses an existing array when possible.
Build the core and adapters from the same checkout.

## Reproducibility

For a fixed seed, KS and Mann–Whitney U estimates agree with and without their
C++ adapters. Each estimator seeds one PCG32 stream for swap indices at construction.
Both paths advance that stream across levels and successive calls to `estimate()`.
Create a separate estimator in each worker for parallel runs.
Estimates for a given seed can differ from versions that drew indices with NumPy.

## Development

```bash
pip install -e './hamstest[dev,plotting]'
ruff format --check .
ruff check .
pytest
```

## Quick start

```python
from hamstest import Estimator, ResamplingOptions, BoundarySelectionOptions
from hamstest.permutation_tests.kstest import KSTest

n, m = 100, 900
test = KSTest(n, m)
target = int(0.333 * n * m)   # score threshold corresponding to target p-value

est = Estimator(test, sample_size=101, move_scale=1.0)
log_p, log_err = est.estimate(target)

import math
print(f"log10(p) = {log_p / math.log(10):.2f} ± {log_err / math.log(10):.2f}")
```

## Implementing a custom test

Subclass two abstract classes:

```python
from hamstest import AbstractPermutationTest, AbstractPermutationTestSubset
import numpy as np

class MyTestSubset(AbstractPermutationTestSubset):
    def get_score(self) -> int:
        # Return the test statistic for the current permutation.
        ...

    def exchange_bits(self, bit_zero: int, bit_one: int) -> None:
        # Swap elements at bit_zero and bit_one between groups.
        # Possibly recalculate internal data, e.g. sum in Mann-Whitney U test
        ...

    def copy(self) -> 'MyTestSubset':
        ...

class MyTest(AbstractPermutationTest):
    def shape(self) -> tuple[int, int]:
        # Returns (n, m): sizes of two groups
        return self.n, self.m

    def create_subset(self, value: np.ndarray) -> MyTestSubset:
        # value is a 0/1 array of length n+m with exactly n ones.
        return MyTestSubset(...)
```

See [hamstest/hamstest/permutation_tests/kstest.py](hamstest/hamstest/permutation_tests/kstest.py) and [hamstest/hamstest/permutation_tests/mannwhitneyutest.py](hamstest/hamstest/permutation_tests/mannwhitneyutest.py) for complete implementations shipped with the package. The small repo-only scripts in [examples/ks_2samp.py](examples/ks_2samp.py) and [examples/mannwhitneyu.py](examples/mannwhitneyu.py) print side-by-side comparisons with SciPy.

## Notebooks

- [notebooks/tutorial.ipynb](notebooks/tutorial.ipynb) — step-by-step guide to implementing a test and running the estimator

The tutorial uses `hamstest.experiments` and `hamstest.plotting`, so install the `plotting` extra before running it.

## Repo layout

```
hamstest/                  Python package + C++ dispatcher (pip install ./hamstest)
hamstest/hamstest/permutation_tests/ Reference permutation-test implementations
hamstest/hamstest/experiments.py Experiment runners and result tables
hamstest/hamstest/plotting.py Plotting helpers
hamstest_adapter_ks/       KS test C++ adapter
hamstest_adapter_mannwhitneyu/ Mann-Whitney U test C++ adapter
examples/                  Repo-only comparison scripts
notebooks/                 Tutorial
```
