"""Clean up solved paths before geometry is made from them."""
import numpy as np
from scipy.optimize import isotonic_regression

MIN_SLOPE = 0.03


def enforce_descent(path, min_slope=MIN_SLOPE):
    """Return a copy whose slope is at least min_slope everywhere, with the smallest change in height."""
    out = np.array(path, dtype=np.double)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(out[:2], axis=1)))])
    out[2] = isotonic_regression(out[2] + min_slope*dist, increasing=False).x - min_slope*dist
    return out


def min_gap(paths):
    """Smallest distance between points of different tracks, mm (lift entry and exit left out)."""
    inner = [p[:, 12:-12].T for p in paths]
    return min(np.linalg.norm(a[:, None] - b[None], axis=2).min()
               for i, a in enumerate(inner) for b in inner[i+1:])
