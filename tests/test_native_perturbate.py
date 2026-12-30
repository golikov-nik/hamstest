import hamstest.subset as subset_module
import numpy as np
import pytest
from hamstest.estimate import Estimator, ResamplingOptions
from hamstest.permutation_tests.kstest import KSTest
from hamstest.permutation_tests.mannwhitneyutest import MannWhitneyUTest
from hamstest.subset import PermutationTestSubset
from hamstest.test import SimplePermutationTest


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
    if native is None or not native.is_test_registered(kind):
        pytest.skip(f"native adapter {kind!r} is not installed")
    return native


def test_default_native_perturbate_states_preserve_subset_order():
    class FirstBitTest(SimplePermutationTest):
        def shape(self):
            return 1, 1

        def calculate_score(self, value):
            return int(value[0])

        def export_native_state(self, value):
            return {"first": int(value[0])}

    test = FirstBitTest()
    subsets = [test.create_subset(np.array(bits)) for bits in [[1, 0], [0, 1]]]
    assert test.native_perturbate_states(subsets) == [{"first": 1}, {"first": 0}]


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
    reference = [p.copy() for p in particles]
    other = Estimator(test, sample_size=5, seed=91, resampling_options=mode)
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
            patch.setattr(subset_module, "_native_fastpath", None)
            expected = other.perturbate(reference, bound, 2, rate)
        assert actual == expected
        assert est.rnd.bit_generator.state == other.rnd.bit_generator.state
        for a, b in zip(particles, reference, strict=True):
            assert a.get_value() == b.get_value()
            assert a.abstract_subset.get_score() == b.abstract_subset.get_score()
            np.testing.assert_array_equal(a.zero_pos, b.zero_pos)
            np.testing.assert_array_equal(a.one_pos, b.one_pos)
            if isinstance(test, KSTest):
                np.testing.assert_array_equal(a.abstract_subset.value, b.abstract_subset.value)
    assert calls == [5 if mode == ResamplingOptions.FULL else 2] * 3


@pytest.mark.parametrize("name", ["gen_zeros", "gen_ones"])
def test_native_perturbate_draws_indices_in_cpp(monkeypatch, name):
    require_adapter("ks")
    est = Estimator(KSTest(3, 5), sample_size=5, seed=0)
    particles = make_particles(est)

    def unexpected(count):
        pytest.fail(f"native loop called {name}")

    monkeypatch.setattr(est, name, unexpected)
    assert est.perturbate(particles, (-1, 0), 2, 1.0) == 1.0


@pytest.mark.parametrize("ranks", [np.arange(8) + 0.5, np.arange(8, dtype=np.int32)])
def test_other_rank_types_keep_per_batch_updates(monkeypatch, ranks):
    native = require_adapter("mannwhitneyu")
    est = Estimator(MannWhitneyUTest(3, 5, ranks), sample_size=5, seed=0)
    particles = make_particles(est)

    def unexpected(*args):
        pytest.fail("these ranks must use the original loop")

    monkeypatch.setattr(native, "run_perturbate", unexpected)
    est.perturbate(particles, (-1, 0), 2, 1.0)
    for particle in particles:
        assert particle.abstract_subset.sum == sum(est.test.test.ranks[particle.one_pos])


def test_mw_shares_one_private_snapshot_per_level():
    ranks = np.arange(16, dtype=np.int64)[::2]
    test = MannWhitneyUTest(3, 5, ranks)
    particles = make_particles(Estimator(test, sample_size=5, seed=0))
    states = test.native_perturbate_states([p.abstract_subset for p in particles])
    snapshot = states[0]["ranks"]
    assert all(s["ranks"] is snapshot for s in states)
    assert not snapshot.flags.writeable
    assert ranks.flags.writeable and not np.shares_memory(snapshot, ranks)
    np.testing.assert_array_equal(snapshot, ranks)
