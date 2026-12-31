import hamstest.subset as subset_module
import numpy as np
import pytest
from hamstest.permutation_tests.kstest import KSTest
from hamstest.subset import PermutationTestSubset
from hamstest.test import PermutationTestWithHashes


def require_adapter(kind):
    fastpath = subset_module._native_fastpath
    if fastpath is None or not fastpath.is_test_registered(kind):
        pytest.skip(f"native adapter {kind!r} is not installed")
    return fastpath


def make_subset(test, bits=(0, 1, 0, 1)):
    value = np.array(bits, dtype=np.int32)
    hashes = np.array([1 << i for i in range(len(value))], dtype=np.uint64)
    ones = np.flatnonzero(value).astype(np.int32)
    return PermutationTestSubset(
        np.flatnonzero(value == 0).astype(np.int32),
        ones,
        int(np.bitwise_xor.reduce(hashes[ones])),
        PermutationTestWithHashes(test, hashes),
        test.create_subset(value),
    )


def test_copy_reuses_zero_score(monkeypatch):
    test = KSTest(2, 2)
    original = make_subset(test)
    assert original.get_sum() == 0
    monkeypatch.setattr(test, "calculate_score", lambda _: pytest.fail("unexpected rescore"))
    clone = original.copy()
    assert clone.get_value() == original.get_value()
    assert not np.shares_memory(clone.abstract_subset.value, original.abstract_subset.value)


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_native_ks_score_exceeds_int32(alternative):
    fastpath = require_adapter("ks")
    n = 50_000
    value = np.zeros(2 * n, dtype=np.int32)
    if alternative == "greater":
        value[:n] = 1
    else:
        value[n:] = 1
    test = KSTest(n, n, alternative=alternative)
    zeros = np.flatnonzero(value == 0).astype(np.int32)
    ones = np.flatnonzero(value).astype(np.int32)
    _, _, results = fastpath.run_perturbate(
        fastpath.prepare_test("ks", test.export_native_params(), test.size),
        [(zeros, ones, 0, test.create_subset(value).export_native_state())],
        np.zeros(test.size, dtype=np.uint64),
        (-1, 0),
        1,
        1,
        np.random.default_rng(0).bit_generator,
    )
    value.fill(0)
    value[ones] = 1
    score = test.calculate_score(value)
    assert score > np.iinfo(np.int32).max
    assert results == [(0, score)]
