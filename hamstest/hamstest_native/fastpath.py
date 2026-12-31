from . import _hamstest_native as _nat
from .registration import is_test_registered as is_test_registered
from .registration import registered_tests as registered_tests

PCG32 = _nat.PCG32
prepare_test = _nat.NativeTest
run_perturbate = _nat.perturbate
