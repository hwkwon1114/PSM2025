"""Configuration loading and reproducible file identities."""
from pathlib import Path
import hashlib
import json
import os
import uuid
import numpy as np

DEFAULT_LOG_NAMES = ('gtop', 'gbot', 'beta')
ROOT = Path(__file__).resolve().parents[2]


def _typed(value):
    if value in ('true', 'false'):
        return value == 'true'
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def _load_solver_options(config_path):
    return {k: _typed(v) for k, v in json.loads(Path(config_path).read_text())['options'].items()}


def resolve(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def _param_scale(name, spec):
    scale = spec.get('scale')
    if scale is not None:
        if scale not in ('log', 'linear'):
            raise ValueError(f"Unknown scale {scale!r} for parameter {name!r}; expected 'log' or 'linear'")
        return scale
    lo = float(spec['bounds'][0])
    return 'log' if (name in DEFAULT_LOG_NAMES and lo > 0.0) else 'linear'


def load_config(path):
    c = json.loads(Path(path).read_text())
    if c.get('schema_version') != 1:
        raise ValueError('Expected calibration schema_version=1')
    if 'solver_config' in c['solver']:
        shared = _load_solver_options(resolve(c['solver']['solver_config']))
        c['solver']['args'] = {**shared, **c['solver']['args']}
    if 'parameters' in c and isinstance(c['parameters'], dict):
        for name, p in c['parameters'].items():
            if not isinstance(p, dict):
                continue
            if 'fixed' in p and 'bounds' not in p:
                val = float(p['fixed'])
                if not np.isfinite(val):
                    raise ValueError(f'Non-finite fixed value for {name}')
                continue
            if 'bounds' not in p:
                continue
            lo, hi = map(float, p['bounds'])
            if not np.isfinite([lo, hi]).all() or not lo < hi:
                raise ValueError(f'Invalid bounds for {name}')
            scale = _param_scale(name, p)
            if scale == 'log' and lo <= 0.0:
                raise ValueError(f'Log-scaled parameter {name} requires positive lower bound')
            if 'initial' in p:
                init = float(p['initial'])
                if not np.isfinite(init) or not lo <= init <= hi:
                    raise ValueError(f'Initial {name} lies outside bounds')
            if name.startswith('ortho') and (lo < -1.0 or hi > 1.0):
                raise ValueError('Orthotropy must lie in [-1, 1]')
    if c['solver']['solve_mode'] not in ('final_only', 'every_cycle'):
        raise ValueError('Invalid solve_mode')
    if c['solver']['args'].get('-nsteps') != 1:
        raise ValueError('Use nsteps=1 for sequences')
    ids = [r['id'] for r in c['cases']]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Cases need unique IDs')
    for r in c['cases']:
        if r['repeat'] < 1 or int(r['repeat']) != r['repeat']:
            raise ValueError('repeat must be a positive integer')
        if r.get('weight', 1) <= 0:
            raise ValueError('Case weights must be positive')
    return c


def initial_parameters(config):
    return {
        k: float(v['fixed'] if 'fixed' in v and 'bounds' not in v else v.get('initial', 0.5 * sum(v['bounds'])))
        for k, v in config.get('parameters', {}).items()
        if isinstance(v, dict)
    }
