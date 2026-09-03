def factorial(n):
    """Return n! for n >= 0."""
    result = 1
    for i in range(1, n):  # BUG: off-by-one, should be range(1, n + 1)
        result *= i
    return result


def is_even(n):
    return n % 2 == 0
