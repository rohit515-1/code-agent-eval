import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from math_utils import factorial, is_even


def test_factorial_small():
    assert factorial(3) == 6


def test_factorial_five():
    assert factorial(5) == 120


def test_factorial_zero():
    assert factorial(0) == 1


def test_is_even_unchanged():
    assert is_even(4) is True
