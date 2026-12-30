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


@pytest.mark.parametrize("alternative", ["greater", "less"])
@pytest.mark.parametrize("minority_bit", [0, 1])
def test_native_ks_reorders_smaller_group_and_rolls_back(monkeypatch, alternative, minority_bit):
    require_adapter("ks")
    bits = np.array([0, 1, 0, 1, 0, 0, 1, 0, 0])
    if minority_bit == 0:
        bits = 1 - bits
    n = int(bits.sum())
    m = len(bits) - n
    native = make_subset(KSTest(n, m, alternative=alternative), bits)
    reference = native.copy()

    # Move across several tracked positions, including rejected swaps within the batch.
    zeros = [0, m - 1, 1, 0, m - 1, 0]
    ones = [n - 1, 0, 1, n - 1, 1, 0]
    bound = (9, 0)
    count = native.perturb_if_bigger_iters(len(zeros), zeros, ones, bound)
    monkeypatch.setattr(subset_module, "_native_fastpath", None)
    expected = reference.perturb_if_bigger_iters(len(zeros), zeros, ones, bound)
    assert 0 < count == expected < len(zeros)
    assert native.get_value() == reference.get_value()
    np.testing.assert_array_equal(native.zero_pos, reference.zero_pos)
    np.testing.assert_array_equal(native.one_pos, reference.one_pos)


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
    result = fastpath.run_bitvector_iters(
        fastpath.prepare_test("ks", test.export_native_params(), test.size),
        np.flatnonzero(value == 0).astype(np.int32),
        np.flatnonzero(value).astype(np.int32),
        0,
        np.zeros(2 * n, dtype=np.uint64),
        0,
        0,
        0,
        [],
        [],
        test.create_subset(value).export_native_state(),
    )
    assert result == (0, 0, n * n)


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
        fastpath.prepare_test(kind, test.export_native_params(), test.size),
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
