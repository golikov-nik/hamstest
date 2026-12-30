from . import _hamstest_native as _nat
from .registration import is_test_registered as is_test_registered
from .registration import registered_tests as registered_tests

prepare_test = _nat.NativeTest
run_bitvector_iters = _nat.bitvector_iters


def run_perturbate(test, particles, hashes, bound, iters, need_accepted, bit_generator):
    """Advance all active particles, using the estimator's NumPy random stream."""
    with bit_generator.lock:
        return _nat.perturbate(
            test,
            particles,
            hashes,
            int(bound[0]),
            int(bound[1]),
            iters,
            need_accepted,
            bit_generator.capsule,
        )
