"""Per-leg diagnostic figures: TDR curtains with composite edges/fits, CRL power, flight-level fields.

The curtain in each panel is that leg's own TDR data; the overlaid edge points and fit lines come from the
azimuthally averaged TC-RADAR composite (stored in eyewall_slopes.pkl), because single-pass slopes were too noisy.
"""
import os
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.gridspec import GridSpec

from . import io, limits, slopes

HALO = {'black': 'white', 'limegreen': 'black'}


def intensity_class(kt, bounds):
    if not np.isfinite(kt):
        return 'cat12'
    if kt < bounds[0]:
        return 'weak'
    if kt < bounds[1]:
        return 'cat12'
    return 'cat35'


CLASS_LABEL = {'weak': 'TS or weaker', 'cat12': 'Cat 1-2', 'cat35': 'Cat 3-5'}


def _fit_lines(ax, x_edge, y_edge, cfg, status_notes, key):
    """Draw edge points and one fit line per configured height range; return legend handles."""
    lp = cfg['leg_plots']
    ax.scatter(x_edge, y_edge, s=14, c='white', edgecolors='k', linewidths=.6, zorder=50)
    handles = []
    for rng, col in zip(lp['tdr_fit_ranges_km'], lp['fit_colors']):
        m, b, n, status = slopes.fit_linear(x_edge, y_edge, rng)
        lab = f'{rng[0]}-{rng[1]} km'
        if status != 'ok':
            xin = np.array([xx for xx, yy in zip(x_edge, y_edge) if rng[0] <= yy <= rng[1]])
            if key == 'dbz' and status == 'constant_radius' and xin.size and xin.max() <= 0.5:
                status = 'edge_at_center_bin (>=20 dBZ in innermost bin at all heights)'
            status_notes.append(f'{key} {lab}: {status}')
            continue
        z = np.linspace(rng[0], rng[1], 20)
        r = (z - b) / m                       # invert z = m r + b to draw within the fit heights only
        halo = HALO.get(col, 'white')
        ln, = ax.plot(r, z, c=col, lw=3.0, zorder=60,
                      path_effects=[pe.Stroke(linewidth=5.5, foreground=halo), pe.Normal()],
                      label=f'{lab} fit (dr/dz = {1 / m:.2f})')
        handles.append(ln)
    return handles


def _curtain(fig, gs, row, ax_share, xs, H, field, cmap, vmin, vmax, cbar_label):
    ax = fig.add_subplot(gs[row, 0], sharex=ax_share) if ax_share is not None else fig.add_subplot(gs[row, 0])
    mesh = ax.pcolormesh(xs, H, field, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    fig.colorbar(mesh, cax=fig.add_subplot(gs[row, 1]), label=cbar_label)
    ax.set_ylabel('Height (km)')
    ax.grid(True)
    return ax


def plot_leg(cfg, leg, table_row, meta_row, lim_row, cloud_row, outpath, focused=False):
    lp = cfg['leg_plots']
    data = xr.open_dataset(os.path.join(cfg['paths']['radial_legs_dir'], leg))
    year = leg[3:7]
    xaxis = np.sqrt(data.fl_x.values ** 2 + data.fl_y.values ** 2)
    good = np.flatnonzero(~np.isnan(xaxis))
    good = good[np.argsort(xaxis[good])]
    xs = xaxis[good]

    def t2(name):  # (time, height) -> (height, time) on the sorted good indices
        return data[name].values.T[:, good]

    def t1(name):
        return data[name].values[good]

    kt = float(meta_row['intensity (kt)'])
    cls = intensity_class(kt, lp['intensity_bounds_kt'])
    vtcap, wcap = lp['vt_caps_ms'][cls], lp['w_caps_ms'][cls]
    tdrH, H = data.tdr_height.values, data.crl_height.values

    nrows = 2 if focused else 6
    fig = plt.figure(figsize=(20, 7.5 if focused else 18))
    gs = GridSpec(nrows, 2, width_ratios=[1, 0.015], wspace=0.04, hspace=0.18)
    notes, axes = [], []
    prod = lp['product']
    row = 0
    ax_first = None

    if not focused:
        # 1) tangential wind + vmax composite edge/fits
        ax = _curtain(fig, gs, row, None, xs, tdrH, t2('tangential_wind'), 'plasma', 0, vtcap, f'TDR Vt (m/s), scale 0-{vtcap}')
        h = _fit_lines(ax, table_row[f'tdr_{prod}_vmax_x_km'], table_row[f'tdr_{prod}_vmax_y_km'], cfg, notes, 'vmax')
        if h:
            ax.legend(handles=h, loc='upper left', fontsize=11, framealpha=.9, title='composite vmax edge', title_fontsize=11)
        ax_first = ax
        ax.set_title(leg[:-3], loc='left')
        ax.set_title(f'{CLASS_LABEL[cls]} ({kt:.0f} kt) | limits: {cfg["crl"]["limits_version"]} | '
                     f'flags CRL {table_row["crl_flag"]}, TDR {table_row["tdr_flag"]}', loc='right', fontsize=12)
        ax.set_ylim(0, 16)
        axes.append(ax)
        row += 1
        # 2) vertical velocity
        ax = _curtain(fig, gs, row, ax_first, xs, tdrH, t2('vertical_wind'), 'bwr', -wcap, wcap, f'TDR W (m/s), scale +/-{wcap}')
        ax.set_ylim(0, 16)
        axes.append(ax)
        row += 1

    # 3) reflectivity + dBZ composite edge/fits
    ax = _curtain(fig, gs, row, ax_first, xs, tdrH, t2('reflectivity'), plt.get_cmap('RdYlBu').reversed(), -10, 50, 'TDR Refl. (dBZ)')
    h = _fit_lines(ax, table_row[f'tdr_{prod}_dbz_x_km'], table_row[f'tdr_{prod}_dbz_y_km'], cfg, notes, 'dbz')
    if h:
        ax.legend(handles=h, loc='upper left', fontsize=11, framealpha=.9, title='composite 20 dBZ edge', title_fontsize=11)
    if ax_first is None:
        ax_first = ax
        ax.set_title(leg[:-3], loc='left')
        ax.set_title(f'{CLASS_LABEL[cls]} ({kt:.0f} kt) | limits: {cfg["crl"]["limits_version"]} | '
                     f'flags CRL {table_row["crl_flag"]}, TDR {table_row["tdr_flag"]}', loc='right', fontsize=12)
    ax.set_ylim(0, 16)
    axes.append(ax)
    row += 1

    # 4) CRL power, cloud heights, limits, fit
    ax = fig.add_subplot(gs[row, 0], sharex=ax_first)
    lo, hi = lp['crl_power_range_db'][year]
    mesh = ax.pcolormesh(xs, H, t2('P_ch1'), vmin=lo, vmax=hi, shading='auto')
    fig.colorbar(mesh, cax=fig.add_subplot(gs[row, 1]), label='CRL Power (dB)')
    ax.scatter(cloud_row['xaxis'], cloud_row['cloud_heights'], c='lightgrey', marker='s', s=6, label='CRL heights', zorder=5)
    inner, outer = lim_row['inner_km'], lim_row['outer_km']
    if np.isfinite(inner) and np.isfinite(outer):
        ax.axvline(inner, c='white', lw=2.5, ls='--', label='eyewall limits')
        ax.axvline(outer, c='white', lw=2.5, ls='--')
        m, b = table_row['crl_slope_m_per_km'], table_row['crl_intercept_m']
        crl_rng = cfg['slopes']['crl_height_range_m']
        if np.isfinite(m) and m != 0:
            r = np.linspace(inner, outer, 50)
            z = m * r + b
            keep = (z >= crl_rng[0]) & (z <= crl_rng[1])
            if keep.any():
                ax.plot(r[keep], z[keep], c='red', lw=3.0, zorder=60,
                        path_effects=[pe.Stroke(linewidth=5.5, foreground='white'), pe.Normal()],
                        label=f'CRL linear fit (dr/dz = {1000 / m:.2f})')
        else:
            notes.append(f'crl: {table_row["crl_fit_status"]}')
    else:
        notes.append('crl: no eyewall limits for this leg')
    ax.set_ylabel('Height (m)')
    ax.set_facecolor('k')
    ax.set_ylim(0, 4000)
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=11, framealpha=1.0, ncols=3, fancybox=False)
    axes.append(ax)
    row += 1

    if not focused:
        # 5) flight-level and SFMR winds
        ax = fig.add_subplot(gs[row, 0], sharex=ax_first)
        fl_ws, fl_vt, sfmr = t1('fl_wind_speed'), t1('fl_vt'), t1('sfmr_surface_wind_speed')
        ax.plot(xs, fl_ws, c='k', label='FL ws')
        ax.plot(xs, sfmr, c='b', label='SFMR ws')
        ax.plot(xs, fl_vt, c='grey', ls='--', label='FL vt')
        ax.legend(loc='upper right', ncol=3, fontsize=11)
        ax.set_ylabel('Wind (m/s)')
        top = np.nanmax(np.array([np.nanmax(fl_ws), np.nanmax(fl_vt), np.nanmax(sfmr)]))
        ax.set_ylim(0, top * 8 / 7)
        ax.grid(True)
        axes.append(ax)
        row += 1
        # 6) flight-level w, T, q
        ax = fig.add_subplot(gs[row, 0], sharex=ax_first)
        fl_w, fl_t, fl_q = t1('fl_w'), t1('fl_T'), t1('fl_wv')
        ax.plot(xs, fl_w, c='k', label='FL w')
        ax.set_ylabel('W (m/s)')
        ax.legend(loc='upper left', fontsize=11)
        wmin, wmax = np.nanmin(fl_w), np.nanmax(fl_w)
        pad = max(abs(wmin), abs(wmax)) / 7
        ax.set_ylim(wmin - pad, wmax + pad)
        tw = ax.twinx()
        tw.plot(xs, fl_t, c='r', label='FL T (C)')
        tw.plot(xs, fl_q, c='b', ls='--', label='q (g/kg)')
        tw.set_ylabel('T (C), q (g/kg)')
        tw.legend(loc='upper right', ncol=2, fontsize=11)
        tmin = np.nanmin([np.nanmin(fl_t), np.nanmin(fl_q)])
        tmax = np.nanmax([np.nanmax(fl_t), np.nanmax(fl_q)])
        tw.set_ylim(tmin - 3, tmax + 3)
        ax.grid(True)
        axes.append(ax)

    ax_first.set_xlim(lp['xlim_km'])
    for a in axes[:-1]:
        a.tick_params(labelbottom=False)
    axes[-1].set_xlabel('Radial Distance (km)')
    if notes:
        axes[-1].text(0.0, -0.32 if not focused else -0.22, 'not drawn: ' + '; '.join(notes), fontsize=12,
                      color='firebrick', transform=axes[-1].transAxes, va='top')
    fig.savefig(outpath, dpi=lp['dpi'], bbox_inches='tight')
    plt.close(fig)
    return notes


def make_leg_plots(cfg, legs=None):
    """Write full and focused figures for each leg. Returns a list of (leg, status) rows."""
    table = pd.read_pickle(os.path.join(cfg['paths']['data_out'], 'eyewall_slopes.pkl')).set_index('flight')
    meta = io.load_metadata(cfg)
    rl = meta['radial_legs'].set_index('flight')
    ch = meta['crl_cloud_heights'].set_index('flight')
    lim = limits.load_limits(cfg, cfg['crl']['limits_version']).set_index('flight')
    lp = cfg['leg_plots']
    if legs is None:
        legs = list(table.index) if lp['mode'] == 'all' else lp['sample_legs']
    out_full = os.path.join(cfg['paths']['figs_out'], 'leg-diagnostics-full')
    out_foc = os.path.join(cfg['paths']['figs_out'], 'leg-diagnostics-focused')
    os.makedirs(out_full, exist_ok=True)
    os.makedirs(out_foc, exist_ok=True)
    results = []
    for leg in legs:
        for focused, folder in ((False, out_full), (True, out_foc)):
            try:
                notes = plot_leg(cfg, leg, table.loc[leg], rl.loc[leg], lim.loc[leg], ch.loc[leg],
                                 os.path.join(folder, leg[:-3] + '.png'), focused=focused)
                results.append((leg, 'focused' if focused else 'full', 'ok', '; '.join(notes)))
            except Exception as e:  # keep going; report at the end
                results.append((leg, 'focused' if focused else 'full', 'ERROR', f'{type(e).__name__}: {e}'))
                traceback.print_exc()
        print(f'  {leg}')
    return results
