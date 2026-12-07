#%%
"""Driver for all eyewall-analysis-testing steps. Options come from config.yaml."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from helpers import io, limits, build, leg_plots, rh_plots, ams_data, ams_figs, ams_cases

#%%
cfg = io.load_config()
phases = cfg['phases']['run']
if len(sys.argv) > 1:   # e.g. `python3 run.py 3b` or `python3 run.py 0 1 2`
    phases = [int(a) if a.isdigit() else a for a in sys.argv[1:]]


def phase0(cfg):
    """Gate: config + old metadata and slope pickles load without errors."""
    md = io.load_metadata(cfg)
    old = io.load_old_slopes(cfg)
    for k, v in {**md, **old}.items():
        print(f'{k:20s} rows={len(v):4d} cols={v.shape[1]}')
    # sanity: every old-slope flight is in the leg metadata
    missing = set(old['slopes']['flight']) - set(md['radial_legs']['flight'])
    assert not missing, f'flights missing from metadata: {missing}'
    print('Phase 0 gate passed.')


def phase1(cfg, rebuild=True):
    """Seed crl_eyewall_limits.csv from the old hard-coded lists and validate it.

    Gates: (a) CSV pivoted to the old layout equals the old eyewall_limits.pkl exactly;
    (b) every flag in the case-by-case file was matched; (c) flag/limit consistency is reported.
    """
    md = io.load_metadata(cfg)
    csv_path = os.path.join(io.HERE, cfg['crl']['limits_csv'])
    if rebuild or not os.path.exists(csv_path):
        table = limits.build_limits_table(md['radial_legs'], cfg['paths']['old_limits_py'],
                                          cfg['paths']['old_case_flags_txt'])
        table.to_csv(csv_path, index=False, float_format='%.2f')
        print(f'wrote {csv_path} ({len(table)} rows)')

    # (a) reload and diff against the old pickle
    new = limits.to_old_columns(limits.load_limits(cfg))
    old = md['eyewall_limits']
    assert (new['flight'].values == old['flight'].values).all(), 'leg order differs'
    for col in old.columns[1:]:
        a, b = new[col].values.astype(float), old[col].values.astype(float)
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        known = {(d['flight'], d['column']): d for d in cfg.get('limits_known_differences', [])}
        unexplained = [f for f in old['flight'].values[bad] if (f, col) not in known]
        print(f'  {col:42s} differences={bad.sum()} unexplained={len(unexplained)}')
        assert not unexplained, f'{col} differs from old pickle for {unexplained}'
        for f in old['flight'].values[bad]:
            d = known[(f, col)]
            i = list(new['flight']).index(f)
            assert np.isclose(a[i], d['csv']) and np.isclose(b[i], d['old_pickle']), 'known difference changed'
            print(f'      known difference: {f} csv={d["csv"]} old pickle={d["old_pickle"]}')

    # (b) flags
    inc = limits.load_limits(cfg, 'inclusive')
    assert (inc['crl_flag'] != '').all() and (inc['tdr_flag'] != '').all(), 'unmatched flags'

    # (c) consistency report for the default (inclusive) limits
    has = inc['inner_km'].notna()
    print('\nInclusive limits vs CRL flag (rows: flag, cols: has limits):')
    print(pd.crosstab(inc['crl_flag'], has))
    print('\nLeg notes (inclusive):'); print(inc['note'].value_counts())
    print('Phase 1 gate passed.')


def plot_phase2_validation(cfg, new, old):
    """New (full precision) vs old (rounded) slopes; points off the 1:1 line are the explained cases."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pairs = [('CRL slope (m/km)', new['crl_slope_m_per_km'], old['crl inclusive slope']),
             ('TDR swath dBZ dz/dr', new['tdr_swath_dbz_slope_dzdr'], old['tc-radar dbz slope']),
             ('TDR swath vmax dz/dr', new['tdr_swath_vmax_slope_dzdr'], old['tc-radar vmax slope']),
             ('TDR merge dBZ dz/dr', new['tdr_merge_dbz_slope_dzdr'], old['tc-radar merge dbz slope'])]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (lab, n, o) in zip(axs, pairs):
        n, o = np.asarray(n, float), np.asarray(o, float)
        lim = np.nanmax(np.r_[n, o]) * 1.05
        ax.plot([0, lim], [0, lim], 'k-', lw=1)
        ax.scatter(o, n, s=25, alpha=.7)
        lost = np.isnan(n) & ~np.isnan(o)
        ax.scatter(o[lost], np.zeros(lost.sum()), marker='x', c='r', s=40, label=f'new = NaN ({lost.sum()})')
        ax.set_xlabel('old pickle'); ax.set_ylabel('rebuilt'); ax.set_title(lab); ax.legend(loc='upper left')
    fig.tight_layout()
    out = os.path.join(cfg['paths']['figs_out'], 'phase2_slopes_new_vs_old.png')
    fig.savefig(out, dpi=150)
    print(f'saved {out}')


def phase2(cfg):
    """Rebuild edges and slopes and diff against the old tdr_crl_tcradar_slopes.pkl.

    Expected differences are classified, not ignored:
      - slopes: old values were rounded to 2 decimals, so |new - old| <= 0.005 is a match
      - degenerate fits (constant radius / too few points): old values were noise, new are NaN
      - legs whose limits changed (the confirmed 24.74 km leg): CRL edges and slope differ
    """
    import copy
    ref_cfg = copy.deepcopy(cfg)   # old settings, for the diff only
    ref_cfg['slopes']['crl_height_range_m'] = cfg['old_reference']['crl_height_range_m']
    ref_cfg['slopes']['tdr_height_range_km'] = cfg['old_reference']['tdr_height_range_km']
    new = build.build_table(ref_cfg)
    old = io.load_old_slopes(cfg)['slopes']
    assert list(new['flight']) == list(old['flight']), 'leg selection/order differs from old pickle'
    print(f'legs: {len(new)} (selection and order identical to old pickle)')

    known_limit_legs = {d['flight'] for d in cfg.get('limits_known_differences', [])}
    report = []

    def compare(label, new_vals, old_vals, tol, flags=None):
        for i, leg in enumerate(new['flight']):
            a, b = new_vals[i], old_vals[i]
            reason = ''
            if np.isnan(a) and np.isnan(b):
                continue
            if flags is not None and flags[i] not in ('ok', ''):
                reason = f'degenerate fit ({flags[i]}); old value was noise'
            elif leg in known_limit_legs and label.startswith('crl'):
                reason = 'confirmed limit change (24.74 km)'
            elif np.isnan(a) != np.isnan(b) or abs(a - b) > tol + 1e-9:   # old values were rounded to 2 decimals (half-way cases hit 0.005)
                reason = 'UNEXPLAINED'
            if reason:
                report.append({'quantity': label, 'flight': leg, 'new': a, 'old': b, 'reason': reason})

    # edges must match exactly
    for product, pre in (('swath', 'tc-radar'), ('merge', 'tc-radar merge')):
        for field in ('dbz', 'vmax'):
            for ax in ('x', 'y'):
                nv = new[f'tdr_{product}_{field}_{ax}_km']
                ov = old[f'{pre} {field} {ax}']
                same = all(np.array_equal(np.array(a, dtype=float), np.array(b, dtype=float)) for a, b in zip(nv, ov))
                print(f'  edges tdr {product} {field} {ax}: identical={same}')
                assert same
            p = f'tdr_{product}_{field}'
            compare(f'{p} slope dz/dr', new[f'{p}_slope_dzdr'].values, old[f'{pre} {field} slope'].values, 0.005,
                    flags=new[f'{p}_fit_status'].values)
    for v in ('exclusive', 'inclusive', 'inclusive_abl'):
        lab = v.replace('_', ' ')
        xs_same = [np.array_equal(np.asarray(a, float), np.asarray(b, float))
                   for a, b in zip(new[f'crl_{v}_x_km'], old[f'crl {lab} x'])]
        bad = [leg for leg, ok in zip(new['flight'], xs_same) if not ok]
        print(f'  edges crl {v} x: {sum(xs_same)}/{len(xs_same)} identical; differing: {[b[3:-3] for b in bad]}')
        assert set(bad) <= known_limit_legs, f'unexpected CRL edge differences: {bad}'
    compare('crl slope m/km', new['crl_slope_m_per_km'].values, old['crl inclusive slope'].values, 0.005)

    rep = pd.DataFrame(report)
    out = os.path.join(cfg['paths']['data_out'], 'phase2_diff_report.csv')
    rep.to_csv(out, index=False)
    working = build.build_table(cfg)   # table with the working settings in config.yaml
    working.to_pickle(os.path.join(cfg['paths']['data_out'], 'eyewall_slopes.pkl'))
    print(f"saved eyewall_slopes.pkl with CRL range {cfg['slopes']['crl_height_range_m']} m, "
          f"TDR range {cfg['slopes']['tdr_height_range_km']} km")
    print(f'\nrecorded differences vs old pickle: {len(rep)} (saved {out})')
    if len(rep):
        print(rep.groupby(['quantity', 'reason']).size().to_string())
    assert not (rep['reason'] == 'UNEXPLAINED').any() if len(rep) else True, 'unexplained differences remain'
    plot_phase2_validation(cfg, new, old)
    print('Phase 2 gate passed.')


#%%
if 0 in phases:
    phase0(cfg)

if 1 in phases:
    phase1(cfg)

if 2 in phases:
    phase2(cfg)


def phase3a(cfg):
    """Per-leg diagnostic figures (full 6-panel and focused dBZ+CRL sets); mode and legs set in config."""
    res = pd.DataFrame(leg_plots.make_leg_plots(cfg), columns=['leg', 'set', 'status', 'notes'])
    out = os.path.join(cfg['paths']['data_out'], 'leg_plots_report.csv')
    res.to_csv(out, index=False)
    print(res['status'].value_counts().to_string())
    print(f'report: {out}')


if '3a' in phases:
    phase3a(cfg)


def phase3b(cfg):
    """Recreate the old radius-height composite figures (swath and merge) and compare slopes with the old pickle."""
    rows = []
    for product in cfg['rh_plots']['products']:
        rows += rh_plots.make_rh_plots(cfg, product)
    res = pd.DataFrame(rows)
    out = os.path.join(cfg['paths']['data_out'], 'rh_plots_slope_agreement.csv')
    res.to_csv(out, index=False)
    print(res.groupby(['product', 'field'])['agree'].agg(['sum', 'count']).to_string())
    print(res[~res['agree']].groupby(['product', 'field', 'status']).size().to_string())
    print(f'report: {out}')


if '3b' in phases:
    phase3b(cfg)


def phase3(cfg):
    """Recreate the AMS poster figures.

    Run twice for the statistics figures: on the OLD pickles (checks the plotting code against the poster) and on the
    REBUILT table (corrected data). Case-study figures use the rebuilt table. Settings are the poster's (old_reference).
    """
    import warnings
    warnings.simplefilter('ignore')
    base = os.path.join(cfg['paths']['figs_out'], 'ams-poster')
    base_old = base + '-old-data-replication'
    dpi = cfg['ams']['dpi']
    new, old = ams_data.new_table(cfg), ams_data.old_table(cfg)
    rows = []

    def save(fig, folder, name):
        os.makedirs(folder, exist_ok=True)
        fig.savefig(os.path.join(folder, name), dpi=dpi, bbox_inches='tight')
        plt_close(fig)

    def plt_close(fig):
        import matplotlib.pyplot as plt
        plt.close(fig)

    for tag, d, folder in (('old data', old, base_old), ('rebuilt', new, base)):
        for tdrtype in ('dbz', 'vmax'):
            fig, ax, st = ams_figs.direct_slope_comparisons(d, tdrtype, 'swath')
            save(fig, folder, f'crl_vs_tdr_{tdrtype}_slopes.png')
            rows.append({'figure': f'crl_vs_tdr_{tdrtype}_slopes', 'data': tag, **st})
        for pi, param in enumerate(['intensity (kt)', 'intensity change (kt/day, -12h to 12h)', 'surface p (hpa)',
                                    'intensity change (hpa/day, -12h to 12h)', 'shearmag (kt)', 'sheardir (degrees)']):
            fig, ax, st = ams_figs.slopes_vs_params(d, param)
            save(fig, os.path.join(folder, 'crl-only-fits'), f'{pi}.png')
            rows.append({'figure': f'crl-only-fits/{pi} ({param})', 'data': tag, **st})
        for pi, param in enumerate(['crl eyewall start', 'tdr swath dbz eyewall start', 'tdr swath vmax eyewall start']):
            fig, ax, st = ams_figs.slopes_vs_rmw(d, param)
            save(fig, os.path.join(folder, 'crl-only-fits'), f'{pi + 6}.png')
            rows.append({'figure': f'crl-only-fits/{pi + 6} ({param})', 'data': tag, **st})
        fig, ax, st = ams_figs.slopes_vs_quadrant(d, 'dbz', 'merge')
        save(fig, folder, '6.png')
        for q, v in st.items():
            rows.append({'figure': f'6.png quadrant {q}', 'data': tag, **v})
        fig, ax, st = ams_figs.environment_bars(d)
        save(fig, folder, 'environment.png')
        rows.append({'figure': 'environment.png', 'data': tag, 'n_legs': st['legs']})
        print(f'  statistics figures done ({tag})')

    # case studies (rebuilt table only)
    for case in cfg['ams']['cases']:
        for name, fn in (('composites', ams_cases.rh_composite), ('crl_slopes', ams_cases.crl_slopes)):
            save(fn(cfg, new, case), base, f'{name}_{case}.png')
        if 'inbound_leg' in cfg['ams']['cases'][case]:
            save(ams_cases.cross_sections(cfg, new, case), base, f'cross_sections_{case}.png')
        try:
            save(ams_cases.goes_figure(cfg, case), base, f'goes_{case}.png')
        except Exception as e:
            print(f'  GOES figure for {case} skipped: {type(e).__name__}: {e}')
        print(f'  case study figures done ({case})')

    res = pd.DataFrame(rows)
    out = os.path.join(cfg['paths']['data_out'], 'ams_recreation_stats.csv')
    res.to_csv(out, index=False)
    print(f'stats: {out}')


if 3 in phases:
    phase3(cfg)
