"""Phase 2: rebuild eyewall edges and slopes for the CRL-matched legs (key-based, not positional)."""
import os

import numpy as np
import pandas as pd
import xarray as xr

from . import edges, io, limits, slopes

VERSIONS = ('exclusive', 'inclusive', 'inclusive_abl')


def select_legs(cfg):
    """Legs with a limit in at least one version (the old dropna(how='all') rule), in metadata order."""
    lim = limits.load_limits(cfg)
    has = lim.groupby('flight', sort=False)['inner_km'].apply(lambda s: s.notna().any())
    return list(has.index[has.values])


def _open_rh(cfg, product):
    path = os.path.join(cfg['paths']['old_eyewall_dir'], cfg['tdr']['radius_height_files'][product])
    ds = xr.open_dataset(path)
    zname = 'level' if 'level' in ds.coords else 'height'
    return ds, zname


def build_table(cfg):
    legs = select_legs(cfg)
    lim = limits.load_limits(cfg).set_index(['flight', 'version'])
    meta = io.load_metadata(cfg)
    ch = meta['crl_cloud_heights'].set_index('flight')
    cutoff = cfg['tdr']['dbz_cutoff']
    eht = tuple(cfg['tdr']['edge_height_range_km'])
    tdr_rng = cfg['slopes']['tdr_height_range_km']
    crl_rng = cfg['slopes']['crl_height_range_m']
    crl_version = cfg['crl']['limits_version']

    rows = {leg: {'flight': leg} for leg in legs}
    flag_src = limits.load_limits(cfg, 'inclusive').set_index('flight')
    for leg in legs:
        rows[leg]['crl_flag'] = flag_src.at[leg, 'crl_flag']
        rows[leg]['tdr_flag'] = flag_src.at[leg, 'tdr_flag']

        # CRL edges for every limits version, slope for the configured version
        for v in VERSIONS:
            inner, outer = lim.at[(leg, v), 'inner_km'], lim.at[(leg, v), 'outer_km']
            x, y = edges.crl_edge(ch.at[leg, 'xaxis'], ch.at[leg, 'cloud_heights'], inner, outer)
            rows[leg][f'crl_{v}_x_km'], rows[leg][f'crl_{v}_y_m'] = x, y
        x, y = rows[leg][f'crl_{crl_version}_x_km'], rows[leg][f'crl_{crl_version}_y_m']
        m, b, n, status = slopes.fit_linear(x, y, crl_rng)
        rows[leg].update(crl_slope_m_per_km=m, crl_intercept_m=b, crl_n_points=n, crl_fit_status=status)
        md, _, _ = slopes.fit_r_on_z(x, y, crl_rng)   # km of radius per m of height
        rows[leg]['crl_slope_drdz_direct'] = md * 1000.0 if np.isfinite(md) else np.nan  # km/km
        rows[leg]['crl_slope_dzdr'] = m / 1000.0 if np.isfinite(m) else np.nan  # km/km
        rows[leg]['crl_intercept_km'] = b / 1000.0 if np.isfinite(b) else np.nan

    # TDR edges (both products, both fields) matched to legs by crlname key
    for product in ('swath', 'merge'):
        ds, zname = _open_rh(cfg, product)
        r, z = ds.r_dist.values, ds[zname].values
        names = [str(n) for n in ds.crlname.values]
        index = {n: i for i, n in enumerate(names)}
        assert set(legs) <= set(index), f'{product}: legs missing from radius-height file'
        dbz, vt = ds.recentered_reflectivity.values, ds.recentered_tangential_wind.values
        for leg in legs:
            i = index[leg]
            for field in ('dbz', 'vmax'):
                if field == 'dbz':
                    x, y = edges.tdr_edge_dbz(dbz[i], r, z, cutoff, eht)
                else:
                    x, y = edges.tdr_edge_vmax(vt[i], r, z, eht)
                m, b, n, status = slopes.fit_linear(x, y, tdr_rng)
                md, _, _ = slopes.fit_r_on_z(x, y, tdr_rng)
                xin = np.array([xx for xx, yy in zip(x, y) if tdr_rng[0] <= yy <= tdr_rng[1]])
                if status == 'constant_radius' and field == 'dbz' and xin[0] == r[0]:
                    # >= cutoff in the innermost bin at every height: no eye edge was detected
                    status, md = 'edge_at_center_bin', np.nan
                p = f'tdr_{product}_{field}'
                rows[leg].update({f'{p}_x_km': x, f'{p}_y_km': y, f'{p}_slope_dzdr': m,
                                  f'{p}_intercept_km': b, f'{p}_n_points': n, f'{p}_fit_status': status,
                                  f'{p}_slope_drdz_direct': md})
    out = pd.DataFrame(list(rows.values()))
    # reported tilt convention (dr/dz), derived from the dz/dr fits
    for c in [c for c in out.columns if c.endswith('_slope_dzdr')]:
        out[c.replace('_dzdr', '_drdz')] = slopes.dr_dz(out[c].values)
    return out
