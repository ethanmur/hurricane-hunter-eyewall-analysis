"""Case-study figures from the AMS poster (Grace and Ian): GOES + flight path, radius-height composite,
CRL eyewall slopes, and TDR/CRL cross sections. Case legs are looked up by name (the old code used hard-coded row indices)."""
import importlib
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.gridspec import GridSpec

from . import io

LABEL_BOX = dict(facecolor='white', edgecolor='black', pad=7, alpha=1.0, linewidth=3.5)


def _panel_label(ax, text, x=0.05, y=0.95):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=30, va='top', ha='left', bbox=LABEL_BOX)


def goes_figure(cfg, case):
    """GOES-16 IR with the flight track, using the old plotting function (read-only import)."""
    c = cfg['ams']['cases'][case]
    for p in (cfg['ams']['goes_helpers_dir'], cfg['ams']['old_plot_module_dir']):
        if p not in sys.path:
            sys.path.append(p)
    goes_dl = importlib.import_module('goes_download_helpers')
    old = importlib.import_module('make_case_study_plots_helpers')
    ds = goes_dl.data_subset(cfg['ams']['goes_dir'], c['goes_file'], tuple(c['lats']), tuple(c['lons']))
    fl = xr.open_dataset(os.path.join(cfg['paths']['crl_dir'], c['fl_file']))
    fig, ax = old.test_plot(ds, channel='ir', lats=tuple(c['lats']), lons=tuple(c['lons']), fill_with_ir=True,
                            add_flight_path=True, fl_data=fl, tcname=c['title'])
    _panel_label(ax, '(a)')
    return fig


def rh_composite(cfg, d, case):
    c = cfg['ams']['cases'][case]
    ds = xr.open_dataset(os.path.join(cfg['paths']['old_eyewall_dir'], cfg['tdr']['radius_height_files']['swath']))
    names = ds.crlname.values.astype(str)
    i = int(np.flatnonzero(names == c['composite_leg'])[0])
    row = d.set_index('flight').loc[c['composite_leg']]
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    im = ax.contourf(ds.r_dist.values, ds.level.values, ds['recentered_reflectivity'].isel(num_cases=i).values.T,
                     cmap='RdYlBu_r', levels=np.arange(-10, 51, 2.5), extend='both')
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label('TDR Reflectivity (dBZ)', size=24, labelpad=20)
    cbar.ax.tick_params(labelsize=18)
    ax.set_xlabel('Radius (km)', fontsize=24)
    ax.set_ylabel('Height (km)', fontsize=24)
    ax.set_xlim([0, 150])
    ax.set_ylim([0, 15])
    x, y = row['tdr_swath_dbz_x_km'], row['tdr_swath_dbz_y_km']
    ax.plot(x, y, lw=.8, ls='--', c='k', zorder=10000)
    ax.scatter(x, y, s=35, c='k', marker='o', zorder=10001)
    ax.tick_params(axis='both', which='both', labelsize=18)
    _panel_label(ax, '(f)')
    return fig


def crl_slopes(cfg, d, case):
    c = cfg['ams']['cases'][case]
    sub = d[d['flight_id'] == c['flight_id']]
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    colors = cm.get_cmap('Blues')(np.linspace(0.2, 1.0, len(sub)))
    n = 1
    for (_, r), col in zip(sub.iterrows(), colors):
        ax.plot(r['crl_x_km'], np.asarray(r['crl_y_m']) / 1000., color=col, label=f'CRL Pass {n}')
        n += 1
    ax.set_xlabel('Radial Distance (km)', fontsize=24, labelpad=15)
    ax.set_ylabel('Height (km)', fontsize=24, labelpad=15)
    ax.set_ylim([0, 4.25])
    ax.set_xlim([0, 55])
    tx, ty = np.array(sub['tdr_swath_dbz_x_km'].values[-1]), np.array(sub['tdr_swath_dbz_y_km'].values[-1])
    ax.plot(tx, ty, lw=1.2, ls='--', c='k', zorder=10000, label='TDR Eyewall')
    ax.scatter(tx, ty, s=20, c='k', marker='o', zorder=10001)
    leg = ax.legend(loc='upper right', fontsize=14, ncols=2, fancybox=False, shadow=False, facecolor='w', edgecolor='k',
                    framealpha=1, borderpad=.5)
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax.tick_params(axis='both', which='both', labelsize=18)
    _panel_label(ax, '(g)')
    return fig


def cross_sections(cfg, d, case):
    c = cfg['ams']['cases'][case]
    ch = io.load_metadata(cfg)['crl_cloud_heights'].set_index('flight')
    dd = d.set_index('flight')
    legs = [c['inbound_leg'], c['outbound_leg']]
    data = [xr.open_dataset(os.path.join(cfg['paths']['radial_legs_dir'], f)) for f in legs]
    pmin = c['crl_power_min_db']
    xlims, ylims, xz, yz = [-200, 200], [0, 18], [-80, 80], [0, 4]
    fig = plt.figure(figsize=(20, 20))
    gs = GridSpec(3, 2, width_ratios=[1, 0.05], wspace=0.1)
    ax0, ax1, ax2 = (fig.add_subplot(gs[k, 0]) for k in range(3))
    c0, c1, c2 = (fig.add_subplot(gs[k, 1]) for k in range(3))
    for k, (leg, cd) in enumerate(zip(legs, data)):
        sgn = -1 if k == 0 else 1
        xa = np.sqrt(cd.fl_x.values ** 2 + cd.fl_y.values ** 2)
        good = np.flatnonzero(~np.isnan(xa))
        xa = sgn * xa[good]
        refl = cd.reflectivity.values.T[:, good]
        power = cd.P_ch1.values.T[:, good]
        H, tdrH = cd.crl_height.values, cd.tdr_height.values
        cmap = plt.get_cmap('RdYlBu').reversed()
        m0 = ax0.pcolormesh(xa, tdrH, refl, cmap=cmap, vmin=-10, vmax=50)
        m1 = ax1.pcolormesh(xa, tdrH, refl, cmap=cmap, vmin=-10, vmax=50)
        m2 = ax2.pcolormesh(xa, H / 1000., power, vmin=pmin, vmax=-10)
        if k == 0:
            for mesh, cax, lab in ((m0, c0, 'TDR Refl. (dBz)'), (m1, c1, 'TDR Refl. (dBz)'), (m2, c2, 'CRL Power (dB)')):
                cb = fig.colorbar(mesh, cax=cax)
                cb.set_label(lab, size=24, labelpad=20)
                cb.ax.tick_params(labelsize=18)
            ax0.set_ylabel('Height (km)', fontsize=24); ax0.set_xlim(xlims); ax0.set_ylim(ylims)
            ax1.set_ylabel('Height (km)', fontsize=24); ax1.set_xlim(xz); ax1.set_ylim(yz)
            ax2.set_ylabel('Height (km)', fontsize=24); ax2.set_facecolor('k'); ax2.set_xlim(xz); ax2.set_ylim(yz)
            ax2.set_xlabel('Distance from TC Center (km)', fontsize=24)
            maxh = yz[1]
            ax0.plot(xz[0] * np.ones(100), np.linspace(0, maxh, 100), c='k', lw=8., zorder=100000)
            ax0.plot(xz[1] * np.ones(100), np.linspace(0, maxh, 100), c='k', lw=8., zorder=100000)
            ax0.plot(np.linspace(xz[0], xz[1], 100), maxh * np.ones(100), c='k', lw=8., zorder=100000)
            _panel_label(ax0, '(c)', .025, .925); _panel_label(ax1, '(d)', .025, .925); _panel_label(ax2, '(e)', .025, .925)
        # cloud heights and eyewall-only heights, by leg name
        cx = sgn * np.asarray(ch.at[leg, 'xaxis'], float)
        chh = np.asarray(ch.at[leg, 'cloud_heights'], float) / 1000.
        ex = sgn * np.asarray(dd.at[leg, 'crl_x_km'], float)
        eh = np.asarray(dd.at[leg, 'crl_y_m'], float) / 1000.
        ax2.scatter(cx, chh, c='lightgrey', marker='s', s=20, label='CRL Heights' if k == 0 else None)
        ax2.scatter(ex, eh, c='y', marker='s', s=26, label='CRL Eyewall Heights' if k == 0 else None, zorder=10000 + k)
    for a in (ax0, ax1, ax2):
        a.tick_params(axis='both', which='both', labelsize=18)
    leg_ = ax2.legend(loc='upper right', fontsize=16, ncols=1, fancybox=False, shadow=False, facecolor='w', edgecolor='k',
                      framealpha=1, borderpad=.5)
    for h in leg_.legend_handles:
        h.set_sizes([100]); h.set_edgecolors('k'); h.set_linewidths(1.5)
    return fig
