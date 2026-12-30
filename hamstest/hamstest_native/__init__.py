from pathlib import Path

from .registration import make_register as make_register
from .registration import registered_tests as registered_tests


def get_include() -> str:
    return str(Path(__file__).resolve().parent.parent)
