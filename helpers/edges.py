"""Eyewall edge finders for TDR radius-height composites and CRL cloud-height profiles.

Logic is a faithful port of the old additional_eyewall_plots.py functions (validated by diff),
without their debug prints.
"""
import numpy as np


def tdr_edge_dbz(dbz, r, z, cutoff=20.0, ht_lims=(0.0, 12.0)):
    """Innermost radius where reflectivity >= cutoff at each height level.

    dbz is (r, z), r increasing outward. Levels with no such radius are skipped.
    NaNs never satisfy the cutoff. Returns (radii_km, heights_km).
    """
    if r[0] > r[-1]:
        r, dbz = r[::-1], dbz[::-1, :]
    xs, ys = [], []
    for k, h in enumerate(z):
        if h < ht_lims[0] or h > ht_lims[1]:
            continue
        idx = np.flatnonzero(dbz[:, k] >= cutoff)
        if idx.size:
            xs.append(float(r[idx[0]]))
            ys.append(float(h))
    return xs, ys


def tdr_edge_vmax(vt, r, z, ht_lims=(0.0, 12.0)):
    """Radius of maximum tangential wind at each height level (all-NaN levels skipped)."""
    xs, ys = [], []
    for k, h in enumerate(z):
        if h < ht_lims[0] or h > ht_lims[1]:
            continue
        col = vt[:, k]
        if np.all(np.isnan(col)):
            continue
        xs.append(float(r[np.nanargmax(col)]))
        ys.append(float(h))
    return xs, ys


def crl_edge(xaxis, cloud_height_m, inner_km, outer_km):
    """CRL cloud-top height samples whose radial position lies within [inner, outer] (km).

    Returns (radius_km, height_m) arrays; empty if limits are NaN.
    """
    xaxis = np.asarray(xaxis, dtype=float)
    heights = np.asarray(cloud_height_m, dtype=float)
    if np.isnan(inner_km) or np.isnan(outer_km):
        return np.array([]), np.array([])
    keep = np.flatnonzero((xaxis >= inner_km) & (xaxis <= outer_km))
    return xaxis[keep], heights[keep]
