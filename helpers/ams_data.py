"""One standardized per-leg table for the AMS figures, built either from the rebuilt slopes ('new')
or from the old pickles ('old'), so the same plotting code can be run on both."""
import copy

import numpy as np
import pandas as pd

from . import build, io

TDR_COLS = [f'tdr_{p}_{f}' for p in ('swath', 'merge') for f in ('dbz', 'vmax')]


def start_at_height(x, y, h=2.0):
    """Edge radius at exactly height h (km), NaN if that level has no edge (old code used list index 3)."""
    y = np.asarray(y, dtype=float)
    hit = np.flatnonzero(np.isclose(y, h))
    return float(np.asarray(x, dtype=float)[hit[0]]) if hit.size else np.nan


def _merge_env(df, cfg):
    md = io.load_metadata(cfg)['radial_legs']
    out = df.merge(md, on='flight', how='left', validate='one_to_one')
    out['flight_id'] = out['flight'].str[3:13]
    return out


def new_table(cfg):
    """Rebuilt table with the settings that produced the poster (old_reference ranges)."""
    ref = copy.deepcopy(cfg)
    ref['slopes']['crl_height_range_m'] = cfg['old_reference']['crl_height_range_m']
    ref['slopes']['tdr_height_range_km'] = cfg['old_reference']['tdr_height_range_km']
    t = build.build_table(ref)
    d = pd.DataFrame({'flight': t['flight']})
    d['crl_dzdr'] = t['crl_slope_dzdr'].values            # km/km, NaN when the fit is not valid
    for c in TDR_COLS:
        d[f'{c}_dzdr'] = t[f'{c}_slope_dzdr'].values
        d[f'{c}_x_km'], d[f'{c}_y_km'] = t[f'{c}_x_km'].values, t[f'{c}_y_km'].values
    d['crl_x_km'], d['crl_y_m'] = t['crl_inclusive_x_km'].values, t['crl_inclusive_y_m'].values
    # RMW proxies, looked up by height (not list position)
    d['crl eyewall start'] = io_inner(cfg, d['flight'])
    d['tdr swath dbz eyewall start'] = [start_at_height(x, y) for x, y in zip(t['tdr_swath_dbz_x_km'], t['tdr_swath_dbz_y_km'])]
    d['tdr swath vmax eyewall start'] = [start_at_height(x, y) for x, y in zip(t['tdr_swath_vmax_x_km'], t['tdr_swath_vmax_y_km'])]
    return _merge_env(d, cfg)


def io_inner(cfg, flights):
    from . import limits
    lim = limits.load_limits(cfg, cfg['crl']['limits_version']).set_index('flight')
    return lim.loc[list(flights), 'inner_km'].values


def old_table(cfg):
    """Same layout, from the old pickles (rounded slopes, noise slopes for degenerate fits, positional RMW proxies)."""
    old = io.load_old_slopes(cfg)
    s, comb = old['slopes'], old['combined'].set_index('flight')
    d = pd.DataFrame({'flight': s['flight'].values})
    d['crl_dzdr'] = s['crl inclusive slope'].values / 1000.
    for p, pre in (('swath', 'tc-radar'), ('merge', 'tc-radar merge')):
        for f in ('dbz', 'vmax'):
            c = f'tdr_{p}_{f}'
            d[f'{c}_dzdr'] = s[f'{pre} {f} slope'].values
            d[f'{c}_x_km'], d[f'{c}_y_km'] = s[f'{pre} {f} x'].values, s[f'{pre} {f} y'].values
    d['crl_x_km'], d['crl_y_m'] = s['crl inclusive x'].values, s['crl inclusive y'].values
    for c in ('crl eyewall start', 'tdr swath dbz eyewall start', 'tdr swath vmax eyewall start'):
        d[c] = comb.loc[d['flight'], c].values
    return _merge_env(d, cfg)
