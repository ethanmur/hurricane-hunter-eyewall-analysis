"""Recreate the old 2x2 radius-height composite figures with edges and fits from the rebuilt table."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from . import io, slopes

PRODUCT = {
    'swath': dict(prefix='tc-radar', w='recentered_vertical_velocity', z='level', folder='tcradar-radius-height-slopes-fit'),
    'merge': dict(prefix='tc-radar merge', w='recentered_upward_air_velocity', z='height',
                  folder='tcradar-radius-height-slopes-fit-merge'),
}


def _header(cfg, product, tdri):
    """Time and SHIPS context shown above each figure (same fields as the old header)."""
    hdr = xr.open_dataset(cfg['paths'][f'tcradar_header_{product}'])
    if product == 'swath':
        def t(kind):
            return (np.datetime64(f"{int(hdr[f'{kind}_swath_year'].values[tdri])}-"
                                  f"{int(hdr[f'{kind}_swath_month'].values[tdri]):02d}-"
                                  f"{int(hdr[f'{kind}_swath_day'].values[tdri]):02d}") +
                    np.timedelta64(round(float(hdr[f'{kind}_swath_hour'].values[tdri]) * 60 +
                                         float(hdr[f'{kind}_swath_min'].values[tdri])), 'm'))
        tdrtime = f"{t('beg')} – {t('end')}"
        dim = 'num_ships_times'
    else:
        tm = (np.datetime64(f"{int(hdr.merge_year.values[tdri])}-{int(hdr.merge_month.values[tdri]):02d}-"
                            f"{int(hdr.merge_day.values[tdri]):02d}") +
              np.timedelta64(round(float(hdr.merge_hour.values[tdri]) * 60 + float(hdr.merge_minute.values[tdri])), 'm'))
        tdrtime = f'{tm}'
        dim = 'ships_lag_times'
    g = lambda v: float(hdr[v].isel(num_cases=tdri, **{dim: 8}).values)   # index 8 = 0 h SHIPS time
    return tdrtime, g('vmax_ships'), g('lat_ships'), g('lon_ships'), g('shrd_ships'), g('shtd_ships')


def make_rh_plots(cfg, product):
    pc = PRODUCT[product]
    rp = cfg['rh_plots']
    table = pd.read_pickle(os.path.join(cfg['paths']['data_out'], 'eyewall_slopes.pkl')).set_index('flight')
    old = io.load_old_slopes(cfg)['slopes'].set_index('flight')
    ds = xr.open_dataset(os.path.join(cfg['paths']['old_eyewall_dir'], cfg['tdr']['radius_height_files'][product]))
    levels, r_dist = ds[pc['z']].values, ds.r_dist.values
    rng = cfg['old_reference']['tdr_height_range_km']
    outdir = os.path.join(cfg['paths']['figs_out'], pc['folder'])
    os.makedirs(outdir, exist_ok=True)
    rows = []

    cfgs = [('recentered_reflectivity', (0, 0), 'Reflectivity (dBZ)', 'RdYlBu_r', -10, 51, 2.5),
            ('recentered_radial_wind', (1, 0), 'Radial Wind (m/s)', 'bwr', -15, 15.1, 2.5),
            ('recentered_tangential_wind', (0, 1), 'Tangential Wind (m/s)', 'plasma', 0, 70.1, 5),
            (pc['w'], (1, 1), 'Vertical Velocity (m/s)', 'bwr', -5, 5.1, 0.5)]
    fields = {'recentered_reflectivity': 'dbz', 'recentered_tangential_wind': 'vmax'}
    colors = {'dbz': ('k', 'royalblue'), 'vmax': ('w', 'c')}   # (edge points, fit line) as in the old figures

    for i, leg in enumerate(ds.crlname.values.astype(str)):
        tdri = int(ds.num_cases.values[i])
        tdrtime, vmax, lat, lon, shrd, shtd = _header(cfg, product, tdri)
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        fig.text(0.5, 1.01, f'CRL: {leg[:-3]}    |    TDR: {tdrtime} \n\nVmax: {vmax:.0f} kt    Lat: {lat:.1f}°N    '
                 f'Lon: {lon:.1f}°    SHRD: {shrd:.1f} kt    SHTD: {shtd:.1f}°',
                 fontsize=13, ha='center', va='bottom', transform=fig.transFigure, linespacing=1.25)
        for var, (ri, ci), label, cmap, vmin, vmaxp, step in cfgs:
            ax = axes[ri, ci]
            im = ax.contourf(r_dist, levels, ds[var].isel(num_cases=i).values.T, cmap=cmap,
                             levels=np.arange(vmin, vmaxp, step), extend='both')
            fig.colorbar(im, ax=ax, label=label, shrink=0.85)
            ax.set_title(var.replace('recentered_', '').replace('_', ' ').title(), fontsize=11)
            ax.set_xlabel('Radius (km)'); ax.set_ylabel('Height (km)')
            ax.set_xlim([0, 210]); ax.set_ylim([0, 15])
            if var not in fields:
                continue
            fld = fields[var]
            xe, ye = table.at[leg, f'tdr_{product}_{fld}_x_km'], table.at[leg, f'tdr_{product}_{fld}_y_km']
            ec, fc = colors[fld]
            ax.plot(xe, ye, lw=.8, ls='--', c=ec if fld == 'vmax' else 'k', zorder=10000)
            ax.scatter(xe, ye, s=35, c=ec, marker='o', zorder=10001)
            m, b, n, status = slopes.fit_linear(xe, ye, rng)
            x = np.linspace(0, 200, 100)
            note = ''
            if status == 'ok':
                ax.plot(x, m * x + b, lw=2, ls='-', c=fc, zorder=100002)
            else:
                note = f'new: no fit ({status})'
            mo, bo = old.at[leg, f"{pc['prefix']} {fld} slope"], old.at[leg, f"{pc['prefix']} {fld} intercept"]
            if rp['overlay_old_fit'] and np.isfinite(mo):
                ax.plot(x, mo * x + bo, lw=1.2, ls=':', c='magenta', zorder=100003)
            for yy in rng:
                ax.axhline(y=yy, c='k', lw=2, ls='--')
            txt = (f'new dz/dr {m:.3f}' if status == 'ok' else note) + f' | old {mo:.2f}'
            ax.text(0.02, 0.97, txt, transform=ax.transAxes, va='top', fontsize=10,
                    bbox=dict(fc='white', ec='k', alpha=.85, pad=2))
            rows.append({'leg': leg, 'product': product, 'field': fld, 'new_dzdr': m, 'old_dzdr': mo,
                         'status': status, 'agree': (status == 'ok' and abs(m - mo) <= 0.005 + 1e-9)})
        plt.tight_layout()
        fig.savefig(os.path.join(outdir, f'{leg}_rh.png'), dpi=rp['dpi'], bbox_inches='tight')
        plt.close(fig)
        print(f'  {product}: {leg}')
    return rows
