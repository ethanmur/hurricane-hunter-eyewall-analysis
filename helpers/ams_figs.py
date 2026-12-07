"""Statistics figures from the 2026 Tropical AMS poster, ported to take a standardized table (see ams_data).

Each function returns (fig, ax, stats) where stats holds the numbers behind the figure, so they can be
checked and compared (old data vs rebuilt data) without reading values off a plot.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import linregress

NICE = {
    'surface p (hpa)': '$P_{surf}$ (hPa)',
    'intensity change (hpa/day, -12h to 12h)': '$P_{surf}$ Change (hPa/day)',
    'shearmag (kt)': 'Shear Magnitude (kt)',
    'intensity (kt)': '$V_{max}$ (kt)',
    'intensity change (kt/day, -12h to 12h)': '$V_{max}$ Change (kt/day)',
    'sheardir (degrees)': 'Shear Direction ($\\degree$)',
    'crl eyewall start': 'CRL Start of Eyewall (km)',
    'tdr swath dbz eyewall start': 'TDR Swath 2 km 20 dBz Location (km)',
    'tdr swath vmax eyewall start': 'TDR Swath 2 km RMW Location (km)',
}


def _inv(a):
    """dz/dr -> dr/dz as in the poster (division by zero gives inf, which simply does not plot)."""
    a = np.asarray(a, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1.0 / a


def _tdr_col(tdrtype, product):
    return f'tdr_{product}_{tdrtype}_dzdr'


def direct_slope_comparisons(d, tdrtype='dbz', product='swath'):
    crlm, tdrm = _inv(d['crl_dzdr'].values), _inv(d[_tdr_col(tdrtype, product)].values)
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.set_xlabel('CRL Eyewall Slopes (dr/dz)', fontsize=28, labelpad=20)
    ax.set_ylabel('TDR Eyewall Slopes (dr/dz)', fontsize=28, labelpad=20)
    ax.plot(np.linspace(-100, 100, 100), np.linspace(-100, 100, 100), c='k', lw=2.5)
    ax.scatter(crlm, tdrm, edgecolors='k', c='grey', alpha=.8, s=160.)
    ax.tick_params(axis='both', which='major', labelsize=24)
    ax.set_xlim(-1, 20)
    ax.set_ylim(-1, 20)
    ok = np.isfinite(crlm) & np.isfinite(tdrm)
    inbox = ok & (crlm >= -1) & (crlm <= 20) & (tdrm >= -1) & (tdrm <= 20)
    stats = {'n_legs': len(d), 'n_both_finite': int(ok.sum()), 'n_in_axes': int(inbox.sum()),
             'median_crl': float(np.nanmedian(crlm[np.isfinite(crlm)])), 'median_tdr': float(np.nanmedian(tdrm[np.isfinite(tdrm)]))}
    if ok.sum() > 2:
        lr = linregress(crlm[ok], tdrm[ok])
        stats.update(r=float(lr.rvalue), p=float(lr.pvalue))
    return fig, ax, stats


def slopes_vs_params(d, param):
    """CRL slope (dr/dz) against an environmental parameter, with the poster's linear fit and r."""
    x, crlm = d[param].values.astype(float), _inv(d['crl_dzdr'].values)
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.set_xlabel(NICE[param], fontsize=20)
    ax.set_ylabel('Eyewall Slopes (dr/dz)', fontsize=20)
    ax.scatter(x, crlm, c='firebrick', alpha=.6, s=100., label='CRL')
    m = np.isfinite(x) & np.isfinite(crlm)
    lr = linregress(x[m], crlm[m])
    xt = np.linspace(np.nanmin(x), np.nanmax(x), 100)
    ax.plot(xt, lr.slope * xt + lr.intercept, c='k', lw=2.5, ls='--', label=f'Best Fit: r={np.round(lr.rvalue, 2)}')
    ax.legend(loc='upper right', fontsize=16)
    ax.set_ylim(-1, 25)
    ax.tick_params(axis='both', which='major', labelsize=20)
    return fig, ax, {'n': int(m.sum()), 'r': float(lr.rvalue), 'p': float(lr.pvalue), 'slope': float(lr.slope)}


def slopes_vs_rmw(d, param):
    """Same as slopes_vs_params, against the three RMW-proxy columns (poster figures 6-8)."""
    return slopes_vs_params(d, param)


def slopes_vs_quadrant(d, tdrtype='dbz', product='merge', quad_col='leg shear quadrant'):
    d = d[np.isfinite(d['crl_dzdr'].values)].reset_index(drop=True)   # poster dropped legs with no CRL fit
    crl_all, tdr_all = d['crl_dzdr'].values, d[_tdr_col(tdrtype, product)].values
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    quadrants = ['DR', 'DL', 'UR', 'UL', 'All']
    ticks, stats = [], {}
    np.random.seed(42)
    limit = 21
    for i, quad in enumerate(quadrants):
        yi = i + 1
        ticks.append(yi)
        mask = np.ones(len(d), bool) if quad == 'All' else (d[quad_col].values == quad)
        crlq, tdrq = _inv(crl_all[mask]), _inv(tdr_all[mask])
        crl_ex, tdr_ex = crlq > limit, tdrq > limit
        crl_med = np.nanmedian(crlq) if np.isfinite(crlq).any() else np.nan
        tdr_med = np.nanmedian(tdrq) if np.isfinite(tdrq).any() else np.nan
        ycrl, ytdr = yi + .2, yi - .2
        yc = ycrl + np.random.uniform(-.04, .04, size=len(crlq))
        yt = ytdr + np.random.uniform(-.04, .04, size=len(tdrq))
        ax.scatter(crlq[~crl_ex], yc[~crl_ex], c='firebrick', alpha=.6, s=80., label='CRL, Single Pass' if i == 0 else '')
        ax.scatter(tdrq[~tdr_ex], yt[~tdr_ex], c='royalblue', alpha=.6, s=80., label='TDR, Flight Composite' if i == 0 else '')
        if crl_ex.sum():
            ax.scatter(22. + np.random.uniform(-.2, .2, size=crl_ex.sum()), yc[crl_ex], c='firebrick', alpha=.6, s=80.)
        if tdr_ex.sum():
            ax.scatter(22. + np.random.uniform(-.2, .2, size=tdr_ex.sum()), yt[tdr_ex], c='royalblue', alpha=.6, s=80.)
        if not np.isnan(crl_med):
            ax.scatter(min(crl_med, limit), ycrl, c='salmon', marker='*', s=350, edgecolors='black', linewidth=2., zorder=5,
                       label='CRL Median' if i == 0 else '')
        if not np.isnan(tdr_med):
            ax.scatter(min(tdr_med, limit), ytdr, c='skyblue', marker='*', s=350, edgecolors='black', linewidth=2., zorder=5,
                       label='TDR Median' if i == 0 else '')
        ax.axhline(yi, color='gray', linestyle='--', linewidth=.8, alpha=.4)
        stats[quad] = {'n_legs': int(mask.sum()), 'n_crl': int(np.isfinite(crlq).sum()), 'n_tdr': int(np.isfinite(tdrq).sum()),
                       'crl_median': float(crl_med), 'tdr_median': float(tdr_med)}
    ax.set_yticks(ticks)
    ax.set_yticklabels(quadrants, fontsize=16)
    ax.set_xlabel('Eyewall Slopes (dr/dz)', fontsize=16)
    ax.set_ylabel('Shear Quadrant', fontsize=16)
    ax.set_ylim(.5, 6.1)
    ax.set_xlim(0, 23)
    ax.axvline(21, color='gray', linestyle='-.', linewidth=1.5, alpha=.8)
    ax.axvspan(21, 23, color='gray', alpha=.1, zorder=0)
    ax.set_xticks([0, 5, 10, 15, 20, 22])
    ax.set_xticklabels(['0', '5', '10', '15', '20', '$\\geq$ 21'], fontsize=16)
    ax.legend(loc='upper left', fontsize=14, ncol=2, fancybox=False, shadow=False, facecolor='w', edgecolor='k',
              framealpha=1, borderpad=.5)
    return fig, ax, stats


def environment_bars(d):
    d = d[np.isfinite(d['crl_dzdr'].values)]
    params = ['surface p (hpa)', 'intensity change (hpa/day, -12h to 12h)', 'shearmag (kt)']
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    tcs21, tcs22 = ['grace', 'henri', 'ida', 'sam'], ['earl', 'fiona', 'ian', 'julia']
    cm21, cm22 = plt.get_cmap('Blues'), plt.get_cmap('Reds')
    colors = {tc: cm21(.3 + .6 * (i / max(1, len(tcs21) - 1))) for i, tc in enumerate(tcs21)}
    colors.update({tc: cm22(.3 + .6 * (i / max(1, len(tcs22) - 1))) for i, tc in enumerate(tcs22)})
    present = d['tc name'].dropna().unique()
    stats = {}
    for idx, param in enumerate(params):
        ax = axes[idx]
        valid = d[[param, 'tc name']].dropna()
        data, labels, cols = [], [], []
        for tc in [t for t in tcs21 if t in present] + [t for t in tcs22 if t in present]:
            v = valid[valid['tc name'] == tc][param].values
            if len(v):
                data.append(v)
                labels.append(tc.capitalize() + f" ('{21 if tc in tcs21 else 22})")
                cols.append(colors[tc])
                if idx == 0:
                    stats[tc] = len(v)
        if data:
            bins = np.linspace(valid[param].min(), valid[param].max(), 15)
            ax.hist(data, bins=bins, stacked=True, label=labels, color=cols, edgecolor='black', linewidth=.5)
            if param == 'intensity change (hpa/day, -12h to 12h)':
                ax.axvline(x=0., c='k', lw=2.5, ls='--')
        ax.set_xlabel(NICE[param], fontsize=14)
        ax.set_ylabel('Count (Radial Legs)', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(axis='y', alpha=.3)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=8, title='TC Name (Year)', title_fontsize=16, fontsize=14,
               bbox_to_anchor=(0.5, -0.15))
    return fig, axes, {'legs': int(len(d)), 'per_tc': stats}
