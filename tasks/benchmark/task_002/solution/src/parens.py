def is_balanced(s: str) -> bool:
    """Return True if parentheses in s are balanced."""
    stack = []
    for ch in s:
        if ch == "(":
            stack.append(ch)
        elif ch == ")":
            if not stack:
                return False
            stack.pop()
    return len(stack) == 0
