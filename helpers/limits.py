"""CRL eyewall limits: seed a CSV from the old hard-coded lists, load it, and validate."""
import ast
import contextlib
import io as _io
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# old function name -> version label used in the CSV
OLD_FUNCS = {
    'crl_eyewall_limits_exclusive': 'exclusive',
    'crl_eyewall_limits_inclusive': 'inclusive',
    'crl_eyewall_limits_inclusive_abl': 'inclusive_abl',
}


def _old_limit_functions(py_path):
    """Compile only the three limit functions from the old script.

    The old script also writes a pickle at import time, so it is never imported or run;
    only the function definitions are extracted with ast.
    """
    tree = ast.parse(open(py_path).read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in OLD_FUNCS]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), py_path, 'exec'), ns)
    return {OLD_FUNCS[n]: ns[n] for n in OLD_FUNCS}


def parse_case_flags(txt_path):
    """Read 'file: crl_flag tdr_flag' lines into a DataFrame."""
    rows = []
    for line in open(txt_path):
        m = re.match(r'^(P3_\S+\.nc):\s+(\w+)\s+(\w+)\s*$', line)
        if m:
            rows.append({'flight': m.group(1), 'crl_flag': m.group(2), 'tdr_flag': m.group(3)})
    return pd.DataFrame(rows)


def leg_keys(flight):
    """Return (flight id such as '20210818H1', pass index) from a leg file name.

    The old code used int(flight[-4]), which only works for single-digit pass numbers.
    """
    m = re.match(r'^P3_(\d{8}H\d)_\d{4}_\d{4}_pass_(\d+)\.nc$', flight)
    if not m:
        raise ValueError(f'unrecognized leg name: {flight}')
    return m.group(1), int(m.group(2))


def build_limits_table(legs, py_path, flags_txt):
    """Long table: one row per (leg, version) with inner/outer limits and flags.

    Reproduces the old mapping exactly, including the manual 20210929H2 pass 6 -> list index 5
    fix, and records where a lookup failed instead of silently writing NaN.
    """
    funcs = _old_limit_functions(py_path)
    # call each function once per flight id; their 'no limits found' prints are expected
    flight_ids = sorted({leg_keys(f)[0] for f in legs['flight']})
    lists = {v: {} for v in funcs}
    with contextlib.redirect_stdout(_io.StringIO()):  # silence the old 'No limits found' prints
        for v, fn in funcs.items():
            for fid in flight_ids:
                lists[v][fid] = fn(fid)

    flags = parse_case_flags(flags_txt).set_index('flight')
    rows = []
    for leg in legs['flight']:
        fid, pass_i = leg_keys(leg)
        list_i = pass_i - 1 if (fid == '20210929H2' and pass_i == 6) else pass_i
        for v in funcs:
            fl = lists[v][fid]
            inner = outer = np.nan
            note = ''
            if len(fl) == 0:
                note = 'flight not in version'
            elif list_i >= len(fl):
                note = 'pass index beyond list'
            elif len(fl[list_i]) == 0:
                note = 'no limits entered'
            else:
                inner, outer = fl[list_i]
            if leg == 'P3_20210821H2_2157_2232_pass_0.nc' and v == 'inclusive':
                note = 'confirmed 24.74 by user; old pickle had 20.51 (script edited after pickle); data wraparound on this pass'
            if leg == 'P3_20210821H2_2157_2232_pass_0.nc' and v == 'inclusive':
                note = 'confirmed 24.74 by user; old pickle had 20.51 (script edited after pickle); data wraparound on this pass'
            rows.append({
                'flight': leg, 'flight_id': fid, 'pass_index': pass_i, 'list_index': list_i,
                'version': v, 'inner_km': inner, 'outer_km': outer,
                'crl_flag': flags['crl_flag'].get(leg, ''), 'tdr_flag': flags['tdr_flag'].get(leg, ''),
                'note': note,
            })
    return pd.DataFrame(rows)


def load_limits(cfg, version=None):
    """Load the CSV; return the long table, or one version indexed like the leg metadata."""
    df = pd.read_csv(os.path.join(HERE, cfg['crl']['limits_csv']))
    df['note'] = df['note'].fillna('')
    df[['crl_flag', 'tdr_flag']] = df[['crl_flag', 'tdr_flag']].fillna('')
    if version is None:
        return df
    return df[df['version'] == version].reset_index(drop=True)


def to_old_columns(df):
    """Pivot the long table back to the old eyewall_limits.pkl column layout for diffing."""
    out = pd.DataFrame({'flight': df['flight'].drop_duplicates().values})
    names = {'exclusive': 'exclusive', 'inclusive': 'inclusive', 'inclusive_abl': 'inclusive abl'}
    for v, label in names.items():
        sub = df[df['version'] == v].set_index('flight')
        out[f'eyewall limits {label}, inner'] = sub['inner_km'].reindex(out['flight']).values
        out[f'eyewall limits {label}, outer'] = sub['outer_km'].reindex(out['flight']).values
    return out
