"""The stride-k operation itself (thesis Section 3.1, Equation 1)."""


def _check(k):
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"stride must be an integer >= 1, got {k!r}")
    return k


def stride_k(h, k):
    """H' = H[::k, :]. Keep tokens 0, k, 2k, ... of `h`, shaped (..., T, D)."""
    return h[..., :: _check(k), :]


def strided_length(n, *strides):
    """Length left after applying each stride in turn: ceil(ceil(n / k1) / k2) ...

    `n` may be an int or an integer tensor of per-sample lengths.
    """
    for k in strides:
        n = (n + _check(k) - 1) // k
    return n
