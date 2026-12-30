import hamstest.subset as subset_module
import numpy as np
import pytest
from hamstest.permutation_tests.kstest import KSTest
from hamstest.permutation_tests.mannwhitneyutest import MannWhitneyUTest
from hamstest.subset import PermutationTestSubset
from hamstest.test import PermutationTestWithHashes


def require_adapter(kind):
    fastpath = subset_module._native_fastpath
    if fastpath is None or not fastpath.is_test_registered(kind):
        pytest.skip(f"native adapter {kind!r} is not installed")
    return fastpath


def make_subset(test):
    value = np.array([0, 1, 0, 1], dtype=np.int32)
    hashes = np.array([1, 2, 4, 8], dtype=np.uint64)
    return PermutationTestSubset(
        np.array([0, 2], dtype=np.int32),
        np.array([1, 3], dtype=np.int32),
        2 ^ 8,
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
def test_native_ks_matches_python_without_rescoring(monkeypatch, alternative):
    require_adapter("ks")
    test = KSTest(2, 2, alternative=alternative)
    native = make_subset(test)
    reference = make_subset(KSTest(2, 2, alternative=alternative))
    monkeypatch.setattr(test, "calculate_score", lambda _: pytest.fail("unexpected rescore"))

    # Empty batch, no-op, accepted swaps, rejected swap, then ties broken by hash.
    for zeros, ones, bound in [
        ([], [], (0, 0)),
        ([0], [2], (0, 0)),
        ([0, 1], [1, 0], (-1, 0)),
        ([0], [0], (4, 15)),
        ([1, 0, 0, 1], [0, 1, 0, 1], (2, 6)),
    ]:
        count = native.perturb_if_bigger_iters(len(zeros), zeros, ones, bound)
        with monkeypatch.context() as patch:
            patch.setattr(subset_module, "_native_fastpath", None)
            expected = reference.perturb_if_bigger_iters(len(zeros), zeros, ones, bound)
        assert count == expected
        assert native.get_value() == reference.get_value()
        np.testing.assert_array_equal(native.zero_pos, reference.zero_pos)
        np.testing.assert_array_equal(native.one_pos, reference.one_pos)
        np.testing.assert_array_equal(native.abstract_subset.value, reference.abstract_subset.value)


@pytest.mark.parametrize(
    "test, bound, expected",
    [
        (KSTest(2, 2), 0, (1, 1 ^ 8, 2)),
        (MannWhitneyUTest(2, 2, np.arange(4)), 0, (1, 1 ^ 8, 3)),
        (MannWhitneyUTest(2, 2, np.arange(4)), 4, (0, 2 ^ 8, 4)),
    ],
)
def test_fastpath_returns_successes_hash_and_final_score(test, bound, expected):
    subset = make_subset(test)
    kind = subset.abstract_subset.native_kind()
    fastpath = require_adapter(kind)
    result = fastpath.run_bitvector_iters(
        kind,
        subset.zero_pos,
        subset.one_pos,
        subset.hash,
        subset.test.hashes,
        bound,
        0,
        1,
        [0],
        [0],
        subset.abstract_subset.export_native_state(),
    )
    assert result == expected
