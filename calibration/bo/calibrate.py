#!/usr/bin/env python3
"""Batch Bayesian calibration of the bilayer growth model against measured surface scans.

Standard batch Bayesian optimization:
  * active parameters are mapped to the unit hypercube (log or linear coordinates);
  * a space-filling Latin-hypercube design initializes the search (no prior data);
  * a Gaussian-process surrogate (Matern-5/2 ARD kernel, standardized outcome) models
    y = -log(J / 1 mm), where J is the equal-weight RMS of the case discrepancies,
        J(theta) = sqrt( (1/K) * sum_c D_c(theta)^2 );
  * batches of q candidates maximize the batch log expected improvement (qLogEI);
  * a failed forward solve is imputed as min(y_valid) - 1;
  * the ARD lengthscales of the final surrogate are reported as sensitivity diagnostics.

Usage:
    python calibration/bo/calibrate.py --config calibration/bo/config_run1_4d.json \
        --output-dir results/run1_4d --binary bin/shell --workers 4 --threads 8
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PARAMETERS = ('gtop', 'gbot', 'ortho_top', 'ortho_bottom', 'beta', 'floor')


def set_solver_environment(threads):
    """Single-threaded BLAS inside each solver; OpenMP threads set per worker."""
    for key in ('BLIS_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    for key in ('BLIS_JC_NT', 'BLIS_PC_NT', 'BLIS_IC_NT', 'BLIS_JR_NT', 'BLIS_IR_NT'):
        os.environ.pop(key, None)


class ParameterSpace:
    """Map between physical parameters and normalized coordinates u in [0, 1]^d."""

    def __init__(self, active, fixed):
        self.names = list(active)
        self.fixed = {k: float(v) for k, v in fixed.items()}
        if sorted(self.names + list(self.fixed)) != sorted(PARAMETERS):
            raise ValueError(f'Active and fixed parameters must partition {PARAMETERS}')
        self.lo = np.array([active[n]['bounds'][0] for n in self.names], float)
        self.hi = np.array([active[n]['bounds'][1] for n in self.names], float)
        self.log = np.array([active[n].get('scale', 'linear') == 'log' for n in self.names])
        if np.any(self.lo >= self.hi) or np.any(self.log & (self.lo <= 0)):
            raise ValueError('Bounds must satisfy lo < hi, and lo > 0 for log-scaled parameters')

    def decode(self, u):
        lo = np.where(self.log, np.log(np.where(self.log, self.lo, 1.0)), self.lo)
        hi = np.where(self.log, np.log(np.where(self.log, self.hi, 1.0)), self.hi)
        v = lo + np.clip(np.asarray(u, float), 0.0, 1.0) * (hi - lo)
        v = np.where(self.log, np.exp(v), v)
        return {**dict(zip(self.names, map(float, v))), **self.fixed}


def evaluate_case(task):
    """Run one forward solve and score it against one measured scan (worker process)."""
    from calibration.ewcal.common import load_config
    from calibration.ewcal.runner import Evaluator
    case_path, values, out_dir, binary, threads, mesh_res = task
    cfg = load_config(case_path)
    case_id = cfg['cases'][0]['id']
    cfg['solver']['executable'] = binary
    cfg['solver']['args']['-hessian_threads'] = threads
    if mesh_res is not None:
        cfg['solver']['args']['-res'] = mesh_res
    cfg['output_dir'], cfg['report_dir'] = out_dir, f'{out_dir}/report'
    try:
        rec = Evaluator(cfg).evaluate_parameters(values, attempt_id=1)
    except Exception as error:  # an unexpected exception is recorded, never silently retried
        rec = {'valid': False, 'failure_class': 'infrastructure', 'error': repr(error)}
    valid = bool(rec.get('valid'))
    return {'case': case_id, 'valid': valid, 'rms_mm': float(rec['cases'][0]['case_rms']) if valid else None,
            'failure_class': None if valid else rec.get('failure_class', 'infrastructure'),
            'error': rec.get('error'), 'seconds': rec.get('seconds'), 'directory': rec.get('directory')}


def evaluate_points(pool, space, points, cases, first_attempt, waves, source, run):
    """Evaluate every candidate on every case in parallel; combine into the joint objective."""
    tasks, keys = [], []
    for case in cases:  # case-major order: long solves are scheduled first
        for i, u in enumerate(points):
            attempt = first_attempt + i
            out_dir = run['output_dir'] / 'candidates' / f'a{attempt:04d}' / Path(case).stem
            tasks.append((str(case), space.decode(u), str(out_dir), run['binary'], run['threads'], run['mesh_res']))
            keys.append(attempt)
    results = list(pool.map(evaluate_case, tasks))
    records = []
    for i, u in enumerate(points):
        attempt = first_attempt + i
        rows = [r for k, r in zip(keys, results) if k == attempt]
        valid = all(r['valid'] for r in rows)
        records.append({
            'attempt': attempt, 'wave': int(waves[i]), 'source': source,
            'x': np.asarray(u, float).tolist(), 'parameters': space.decode(u), 'valid': valid,
            'objective_mm': math.sqrt(np.mean([r['rms_mm'] ** 2 for r in rows])) if valid else None,
            'case_rms_mm': {r['case']: r['rms_mm'] for r in rows},
            'failure_class': next((r['failure_class'] for r in rows if not r['valid']), None),
            'cases': rows})
    with open(run['output_dir'] / 'evaluations.jsonl', 'a') as log:
        for rec in records:
            log.write(json.dumps(rec) + '\n')
    return records


def training_targets(records):
    """y = -log(J / 1 mm); failed evaluations are imputed as min(y_valid) - 1."""
    y = np.array([-math.log(r['objective_mm']) if r['valid'] else np.nan for r in records])
    ok = np.isfinite(y)
    y[~ok] = (y[ok].min() - 1.0) if ok.any() else -math.log(10.0)
    return y


def fit_gp(X, y, seed):
    """GP surrogate: Matern-5/2 ARD kernel, standardized outcome, exact marginal likelihood."""
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood
    torch.manual_seed(seed)
    train_X = torch.tensor(X, dtype=torch.double)
    train_Y = torch.tensor(y, dtype=torch.double).unsqueeze(-1)
    gp = SingleTaskGP(train_X, train_Y,
                      covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=train_X.shape[-1])),
                      outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp, train_Y


def propose(X, y, q, seed):
    """Fit the GP surrogate and maximize qLogEI over [0, 1]^d."""
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.optim import optimize_acqf
    gp, train_Y = fit_gp(X, y, seed)
    d = np.asarray(X).shape[-1]
    acquisition = qLogExpectedImprovement(model=gp, best_f=train_Y.max())
    bounds = torch.stack([torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)])
    candidates, _ = optimize_acqf(acquisition, bounds=bounds, q=q, num_restarts=10, raw_samples=256)
    return candidates.detach().cpu().numpy()


def gp_diagnostics(space, records, seed):
    """ARD lengthscales of the final surrogate, in unit-cube and physical units.

    Physical span = lengthscale x coordinate range: decades for log-scaled parameters,
    parameter units for linear ones. Larger values mean a flatter response.
    """
    span = np.array([math.log10(h / l) if g else h - l for l, h, g in zip(space.lo, space.hi, space.log)])
    valid = [r for r in records if r['valid']]
    sets = {'all_imputed': records}
    if len(valid) >= 4:
        sets['valid_only'] = valid
    out = {}
    for label, recs in sets.items():
        gp, _ = fit_gp(np.array([r['x'] for r in recs]), training_targets(recs), seed)
        ls = gp.covar_module.base_kernel.lengthscale.detach().reshape(-1).cpu().numpy()
        out[label] = {
            'n_points': len(recs),
            'lengthscales_unit_cube': dict(zip(space.names, map(float, ls))),
            'lengthscales_physical_span': dict(zip(space.names, map(float, ls * span))),
            'physical_span_units': {n: 'decades' if g else 'linear' for n, g in zip(space.names, space.log)},
            'outputscale': float(gp.covar_module.outputscale.item()),
            'noise': float(gp.likelihood.noise.item())}
    return out


def best_through(records, wave):
    values = [r['objective_mm'] for r in records if r['valid'] and r['wave'] <= wave]
    return min(values) if values else math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT / 'bin' / 'shell')
    parser.add_argument('--workers', type=int, default=4, help='concurrent forward solves')
    parser.add_argument('--threads', type=int, default=8, help='OpenMP threads per forward solve')
    parser.add_argument('--init-points', type=int)
    parser.add_argument('--bo-evals', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--mesh-res', type=float, help='override the case mesh resolution (-res)')
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())
    n_init = spec['init_points'] if args.init_points is None else args.init_points
    n_bo = spec['bo_evals'] if args.bo_evals is None else args.bo_evals
    q = spec['batch_size'] if args.batch_size is None else args.batch_size
    if n_init < 1 or n_bo < 0 or q < 1:
        raise ValueError('init_points and batch_size must be >= 1 and bo_evals >= 0')
    seed = int(spec['seed'])
    space = ParameterSpace(spec['active'], spec['fixed'])
    calibration_cases = [ROOT / c for c in spec['calibration_cases']]
    validation_cases = [ROOT / c for c in spec.get('validation_cases', [])]
    out = args.output_dir.resolve()
    if (out / 'evaluations.jsonl').exists():
        raise FileExistsError(f'{out} already contains a calibration; choose a new --output-dir')
    out.mkdir(parents=True, exist_ok=True)
    run = {'output_dir': out, 'binary': str(args.binary.resolve()), 'threads': args.threads,
           'mesh_res': args.mesh_res}
    set_solver_environment(args.threads)
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    from scipy.stats import qmc
    started, stop_reason = time.time(), f'completed {n_init} initial + {n_bo} Bayesian evaluations'
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        design = qmc.LatinHypercube(d=len(space.names), optimization='random-cd', seed=seed).random(n_init)
        records = evaluate_points(pool, space, design, calibration_cases, 1,
                                  [i // q + 1 for i in range(n_init)], 'lhs', run)
        wave = math.ceil(n_init / q)
        print(f'Initial design: {sum(r["valid"] for r in records)}/{n_init} valid, '
              f'best J = {best_through(records, wave):.4f} mm', flush=True)
        while len(records) < n_init + n_bo:
            wave += 1
            q_now = min(q, n_init + n_bo - len(records))
            X = np.array([r['x'] for r in records])
            batch = propose(X, training_targets(records), q_now, seed + wave)
            records += evaluate_points(pool, space, batch, calibration_cases, len(records) + 1,
                                       [wave] * q_now, 'qlogei', run)
            best_now = best_through(records, wave)
            print(f'Wave {wave}: {len(records)} evaluations, best J = {best_now:.4f} mm', flush=True)
            if wave >= spec.get('early_stop_start_wave', math.inf):
                best_before = best_through(records, wave - spec['early_stop_window_waves'])
                if best_before - best_now < spec['early_stop_rel_tol'] * best_before:
                    stop_reason = (f'relative improvement < {spec["early_stop_rel_tol"]:.3%} over the last '
                                   f'{spec["early_stop_window_waves"]} waves (wave {wave})')
                    break

        valid = [r for r in records if r['valid']]
        best = min(valid, key=lambda r: r['objective_mm']) if valid else None
        validation = []
        if best is not None and validation_cases:
            tasks = [(str(c), best['parameters'], str(out / 'validation' / c.stem), run['binary'],
                      args.threads, args.mesh_res) for c in validation_cases]
            validation = list(pool.map(evaluate_case, tasks))

    diagnostics = gp_diagnostics(space, records, seed) if len(records) >= 2 else {}
    summary = {
        'stop_reason': stop_reason, 'wall_clock_hours': (time.time() - started) / 3600.0,
        'evaluations': len(records), 'valid_evaluations': len(valid),
        'failures': {k: sum(r['failure_class'] == k for r in records) for k in ('solver', 'timeout', 'infrastructure')},
        'settings': {'config': spec, 'init_points': n_init, 'bo_evals': n_bo, 'batch_size': q,
                     'workers': args.workers, 'threads': args.threads, 'mesh_res': args.mesh_res,
                     'binary': run['binary']},
        'best': best, 'validation': validation, 'gp_diagnostics': diagnostics}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if best is not None:
        print(f'Best attempt {best["attempt"]}: J = {best["objective_mm"]:.4f} mm, '
              f'cases = {best["case_rms_mm"]}, parameters = {best["parameters"]}', flush=True)
    for v in validation:
        print(f'Validation {v["case"]}: valid = {v["valid"]}, RMS = {v["rms_mm"]}', flush=True)
    for label, diag in diagnostics.items():
        print(f'GP ARD lengthscales ({label}, n = {diag["n_points"]}): ' + ', '.join(
            f'{n} = {diag["lengthscales_unit_cube"][n]:.3f} '
            f'({diag["lengthscales_physical_span"][n]:.3g} {diag["physical_span_units"][n]})'
            for n in space.names), flush=True)


if __name__ == '__main__':
    main()
