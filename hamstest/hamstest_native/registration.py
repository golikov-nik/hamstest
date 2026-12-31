from importlib import import_module

_registered_tests: set[str] = set()


def registered_tests() -> tuple[str, ...]:
    return tuple(sorted(_registered_tests))


def is_test_registered(name: str) -> bool:
    return name in _registered_tests


def make_register(package: str, extension: str, default_name: str):
    def register(name: str = default_name):
        from ._hamstest_native import register_test

        module = import_module(extension, package=package)
        register_test(name, module.make_adapter_capsule())
        _registered_tests.add(name)

    return register
