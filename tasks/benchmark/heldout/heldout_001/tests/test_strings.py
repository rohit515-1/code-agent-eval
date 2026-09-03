import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from strings import reverse_string, shout


def test_reverse_basic():
    assert reverse_string("abc") == "cba"


def test_reverse_empty():
    assert reverse_string("") == ""


def test_reverse_palindrome():
    assert reverse_string("level") == "level"


def test_shout_unchanged():
    assert shout("hi") == "HI!"
