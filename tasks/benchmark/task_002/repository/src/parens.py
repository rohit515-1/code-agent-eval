def is_balanced(s: str) -> bool:
    """Return True if parentheses in s are balanced."""
    stack = []
    for ch in s:
        if ch == "(":
            stack.append(ch)
        elif ch == ")":
            stack.pop()  # BUG: no check that stack is non-empty first
    return len(stack) == 0
