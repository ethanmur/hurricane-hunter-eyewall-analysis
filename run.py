#%%
"""Driver for all eyewall-analysis-testing steps. Options come from config.yaml."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from helpers import io, limits

#%%
cfg = io.load_config()
phases = cfg['phases']['run']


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


#%%
if 0 in phases:
    phase0(cfg)

if 1 in phases:
    phase1(cfg)
