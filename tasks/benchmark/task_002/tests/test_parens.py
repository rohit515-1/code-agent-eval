import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from parens import is_balanced


def test_balanced_simple():
    assert is_balanced("()") is True


def test_balanced_nested():
    assert is_balanced("(())") is True


def test_unbalanced_extra_close():
    assert is_balanced(")(") is False


def test_lone_closing_bracket():
    assert is_balanced(")") is False


def test_empty_string():
    assert is_balanced("") is True
