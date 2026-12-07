"""Config loading and read-only dataset loaders."""
import os
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.path.join(HERE, 'config.yaml')
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ('data_out', 'figs_out'):
        os.makedirs(cfg['paths'][key], exist_ok=True)
    return cfg


def load_metadata(cfg):
    """Per-leg metadata, inbound/outbound and full-flight metadata (read-only)."""
    d = cfg['paths']['metadata_dir']
    return {
        'radial_legs': pd.read_pickle(os.path.join(d, 'metadata_radial_legs.pkl')),
        'eyewall_limits': pd.read_pickle(os.path.join(d, 'eyewall_limits.pkl')),
        'crl_cloud_heights': pd.read_pickle(os.path.join(d, 'crl_cloud_heights.pkl')),
    }


def load_old_slopes(cfg):
    """Old reference outputs, used only for diff validation."""
    d = cfg['paths']['old_eyewall_dir']
    return {
        'slopes': pd.read_pickle(os.path.join(d, 'tdr_crl_tcradar_slopes.pkl')),
        'combined': pd.read_pickle(os.path.join(d, 'combined_data.pkl')),
    }
