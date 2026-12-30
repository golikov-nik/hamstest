try:
    from . import _hamstest_native as _nat
except ImportError:
    import _hamstest_native as _nat  # pragma: no cover

_REGISTERED_TESTS: set[str] = set()


def run_bitvector_iters(
    kind,
    zero_pos,
    one_pos,
    current_hash,
    hashes,
    bound_score,
    bound_hash,
    iters,
    bits_zero,
    bits_one,
    state,
    seed=0,
) -> tuple[int, int, int]:
    """Return (successes, hash, score) for the final state of the batch."""
    return _nat.bitvector_iters(
        kind,
        zero_pos,
        one_pos,
        current_hash,
        hashes,
        bound_score,
        bound_hash,
        iters,
        bits_zero,
        bits_one,
        state,
        seed,
    )


def run_perturbate(kind, particles, hashes, bound, iters, need_accepted, bit_generator):
    """Advance all active particles, using the estimator's NumPy random stream."""
    with bit_generator.lock:
        return _nat.perturbate(
            kind,
            particles,
            hashes,
            int(bound[0]),
            int(bound[1]),
            iters,
            need_accepted,
            bit_generator.capsule,
        )


def register_test(name: str, capsule):
    result = _nat.register_test(name, capsule)
    _REGISTERED_TESTS.add(name)
    return result


def is_test_registered(name: str) -> bool:
    return name in _REGISTERED_TESTS


def registered_tests() -> tuple[str, ...]:
    return tuple(sorted(_REGISTERED_TESTS))


# Expose capsule name for adapters to use (optional nicety)
CAPSULE_NAME = "hamstest_native.adapter_v1"
