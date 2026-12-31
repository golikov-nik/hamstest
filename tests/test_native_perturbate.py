import weakref
from unittest.mock import Mock

import hamstest.subset as subset_module
import numpy as np
import pytest
from hamstest.estimate import Estimator, ResamplingOptions
from hamstest.permutation_tests.kstest import KSTest
from hamstest.permutation_tests.mannwhitneyutest import MannWhitneyUTest
from hamstest.subset import PermutationTestSubset
from hamstest.test import SimplePermutationTest
from hamstest_native.fastpath import PCG32


def make_particles(estimator):
    rng = np.random.default_rng(123)
    particles = []
    for _ in range(estimator.sample_size):
        value, hash_value = estimator.test.gen_rand_value(rng)
        particles.append(
            PermutationTestSubset(
                rng.permutation(np.flatnonzero(value == 0)).astype(np.int32),
                rng.permutation(np.flatnonzero(value)).astype(np.int32),
                hash_value,
                estimator.test,
                estimator.test.test.create_subset(value),
            )
        )
    return particles


def require_adapter(kind):
    native = subset_module._native_fastpath
    if not native.is_test_registered(kind):
        pytest.skip(f"native adapter {kind!r} is not installed")
    return native


def test_pcg32_draws_continue_across_batches():
    # Low 16 bits of the PCG reference sequence for initial state 42, stream 54.
    rng = PCG32(42, 54)
    np.testing.assert_array_equal(rng.integers(2**16, 3), [0x02B7, 0xF409, 0x3330])
    np.testing.assert_array_equal(rng.integers(2**16, 3), [0xF293, 0x784B, 0x606E])


def test_simple_subset_exports_its_value():
    class FirstBitTest(SimplePermutationTest):
        def shape(self):
            return 1, 1

        def calculate_score(self, value):
            return int(value[0])

    test = FirstBitTest()
    value = np.array([1, 0])
    subset = test.create_subset(value)
    assert test.export_native_params() == {}
    assert subset.export_native_state()["value"] is value


@pytest.mark.parametrize(
    "test",
    [
        KSTest(3, 8),
        KSTest(8, 3, alternative="less"),
        KSTest(2, 1),
        MannWhitneyUTest(3, 8, [-2, 1, 1, 4, 5, -3, 6, 7, 7, 8, 9]),
    ],
)
@pytest.mark.parametrize("mode", [ResamplingOptions.FULL, ResamplingOptions.PARTIAL])
def test_native_perturbate_matches_python(monkeypatch, test, mode):
    est = Estimator(test, sample_size=5, seed=91, resampling_options=mode)
    particles = make_particles(est)
    native = require_adapter(particles[0].abstract_subset.native_kind())
    other = Estimator(test, sample_size=5, seed=91, resampling_options=mode)
    reference = make_particles(other)
    numpy_state = est.rnd.bit_generator.state
    run = native.run_perturbate
    calls = []

    def record(*args):
        calls.append(len(args[1]))
        return run(*args)

    monkeypatch.setattr(native, "run_perturbate", record)
    # The first level accepts only no-ops and requires repeated sweeps.
    # The next one also exercises hash tie-breaking on the updated particles.
    for bound, rate in [((10_000, 0), 1.0), (particles[0].get_value(), 0.3), ((-100, 0), 1.0)]:
        actual = est.perturbate(particles, bound, 2, rate)
        with monkeypatch.context() as patch:
            patch.setattr(native, "is_test_registered", lambda _: False)
            expected = other.perturbate(reference, bound, 2, rate)
        assert actual == expected
        assert est.rnd.bit_generator.state == other.rnd.bit_generator.state == numpy_state
        for a, b in zip(particles, reference, strict=True):
            assert a.get_value() == b.get_value()
            assert a.abstract_subset.get_score() == b.abstract_subset.get_score()
            np.testing.assert_array_equal(a.zero_pos, b.zero_pos)
            np.testing.assert_array_equal(a.one_pos, b.one_pos)
            if isinstance(test, KSTest):
                np.testing.assert_array_equal(a.abstract_subset.value, b.abstract_subset.value)
    np.testing.assert_array_equal(est.pcg.integers(2**16, 8), other.pcg.integers(2**16, 8))
    assert calls == [5 if mode == ResamplingOptions.FULL else 2] * 3


def test_native_perturbate_draws_indices_in_cpp(monkeypatch):
    native = require_adapter("ks")
    est = Estimator(KSTest(3, 5), sample_size=5, seed=0)
    particles = make_particles(est)

    def unexpected(*args):
        pytest.fail("native loop called back into Python for indices")

    monkeypatch.setattr(native.PCG32, "integers", unexpected)
    assert est.perturbate(particles, (-1, 0), 2, 1.0) == 1.0


def test_mw_restores_rank_sum_without_rescoring(monkeypatch):
    require_adapter("mannwhitneyu")
    ranks = np.arange(8, dtype=np.int64)
    est = Estimator(MannWhitneyUTest(3, 5, ranks), sample_size=5, seed=0)
    particles = make_particles(est)
    monkeypatch.setattr(np, "dot", lambda *_: pytest.fail("unexpected rescore"))
    est.perturbate(particles, (-1, 0), 2, 1.0)
    for p in particles:
        assert p.get_sum() == p.abstract_subset.sum == ranks[p.one_pos].sum()


def test_mw_rejects_fractional_ranks():
    with pytest.raises(TypeError):
        MannWhitneyUTest(3, 5, np.arange(8) + 0.5)


def test_mw_only_exports_ranks_on_the_test():
    ranks = np.arange(8, dtype=np.int64)
    ranks.flags.writeable = False
    test = MannWhitneyUTest(3, 5, ranks)
    assert test.export_native_params()["ranks"] is ranks
    for particle in make_particles(Estimator(test, sample_size=5, seed=0)):
        subset = particle.abstract_subset
        assert subset.export_native_state() == {"sum": subset.sum}


@pytest.mark.parametrize(
    "test, kind, state_key, target",
    [
        (KSTest(4, 7, alternative="less"), "ks", "value", 26),
        (MannWhitneyUTest(4, 7, np.arange(11)), "mannwhitneyu", "sum", 33),
        (MannWhitneyUTest(4, 7, np.arange(11, dtype=np.int32)), "mannwhitneyu", "sum", 33),
        (MannWhitneyUTest(4, 7, np.arange(22)[::2]), "mannwhitneyu", "sum", 66),
    ],
)
def test_native_test_reused_across_estimates(monkeypatch, test, kind, state_key, target):
    native = require_adapter(kind)
    est = Estimator(test, sample_size=21, seed=17)
    pcg = est.pcg
    reference = Estimator(test, sample_size=21, seed=17)
    export = Mock(wraps=test.export_native_params)
    prepare = Mock(wraps=native.prepare_test)
    run = Mock(wraps=native.run_perturbate)
    monkeypatch.setattr(test, "export_native_params", export)
    monkeypatch.setattr(native, "prepare_test", prepare)
    monkeypatch.setattr(native, "run_perturbate", run)

    for _ in range(2):
        run.reset_mock()
        actual = est.estimate(target)
        assert export.call_count == prepare.call_count == 1
        assert run.call_count > 1
        for call in run.call_args_list:
            assert call.args[0] is est.test.native_test
            assert call.args[-1] is pcg
            assert all(state.keys() == {state_key} for *_, state in call.args[1])
        with monkeypatch.context() as patch:
            patch.setattr(native, "is_test_registered", lambda _: False)
            expected = reference.estimate(target)
        np.testing.assert_array_equal(actual, expected)
        assert est.rnd.bit_generator.state == reference.rnd.bit_generator.state


def test_mw_borrows_contiguous_ranks_for_the_native_test_lifetime():
    native = require_adapter("mannwhitneyu")
    ranks = np.arange(9, dtype=np.int64)[1:]
    ranks.flags.writeable = False
    ref = weakref.ref(ranks)
    context = native.prepare_test("mannwhitneyu", {"ranks": ranks}, len(ranks))
    del ranks
    assert ref() is not None
    del context
    assert ref() is None
