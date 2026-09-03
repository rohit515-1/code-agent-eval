import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lists import max_of, total


def test_max_middle():
    assert max_of([1, 5, 3]) == 5


def test_max_last():
    assert max_of([1, 2, 9]) == 9


def test_max_single():
    assert max_of([7]) == 7


def test_total_unchanged():
    assert total([1, 2, 3]) == 6
