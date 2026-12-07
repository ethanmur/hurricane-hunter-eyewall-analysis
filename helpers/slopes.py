"""Linear slope fits for eyewall edges (full precision, no rounding)."""
import numpy as np


def _select(x, y, y_range):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = (y >= y_range[0]) & (y <= y_range[1]) & np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def fit_linear(x, y, y_range):
    """Least-squares z = m*r + b over points with y_range[0] <= y <= y_range[1] (old convention).

    m is dz/dr. Returns (m, b, n, status). status is 'ok', 'too_few_points' (n < 2) or
    'constant_radius' (all radii identical, so dz/dr is undefined). The old code ran polyfit on
    constant-radius data anyway and returned numerical noise; here m, b are NaN instead.
    """
    xs, ys = _select(x, y, y_range)
    n = int(xs.size)
    if n < 2:
        return np.nan, np.nan, n, 'too_few_points'
    if np.ptp(xs) == 0:
        return np.nan, np.nan, n, 'constant_radius'
    m, b = np.polyfit(xs, ys, 1)
    return float(m), float(b), n, 'ok'


def fit_r_on_z(x, y, y_range):
    """Least-squares r = m*z + b (m is dr/dz directly); a vertical edge gives m = 0, not NaN.

    Returns (m, b, n); NaN if fewer than 2 points.
    """
    xs, ys = _select(x, y, y_range)
    n = int(xs.size)
    if n < 2:
        return np.nan, np.nan, n
    if np.ptp(xs) == 0:
        return 0.0, float(xs[0]), n
    m, b = np.polyfit(ys, xs, 1)
    return float(m), float(b), n


def dr_dz(dz_dr):
    """Reported tilt convention used in the old plots: dr/dz = 1 / (dz/dr); 0 or NaN -> NaN."""
    dz_dr = np.asarray(dz_dr, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = 1.0 / dz_dr
    out[~np.isfinite(out)] = np.nan
    return out
