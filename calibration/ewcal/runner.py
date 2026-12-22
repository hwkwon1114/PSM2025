"""Isolated solver runs, completion checks, and surface-to-surface objective evaluation."""
from pathlib import Path
import copy
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import uuid
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy
from .common import resolve, digest, save_json
from .geometry import read_mesh, points, remove_solver_rigid_motion, write_mesh, reference_dual_areas
from .material_frame import METHOD as MATERIAL_METHOD, score_material_frame
from .progress import message, latest_status

HARDENING_KEYS = ('beta', 'floor')


def sanitize_for_json(obj):
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    return obj


class SolverFailure(RuntimeError):
    pass


class SolverProcessFailure(SolverFailure):
    """Explicit process evidence; unknown exits are classified as infrastructure."""

    def __init__(self, msg, evidence):
        super().__init__(msg)
        self.evidence = evidence


def termination_evidence(code, cwd):
    evidence = {'return_code': code, 'numerical': False, 'reason': 'unexplained_process_exit'}
    if code != -signal.SIGABRT:
        return evidence
    lines = (cwd / 'solver.log').read_text(errors='replace').splitlines()
    reports = [line for line in lines if line.startswith('[native_hybrid] ')]
    if not reports:
        return evidence
    row = dict(re.findall(r'(\w+)=([^\s]+)', reports[-1]))
    recognized = (
        'time_cap',
        'iteration_cap',
        'evaluation_cap',
        'hessian_cap',
        'indefinite_curvature',
        'newton_stagnation',
        'line_search_failed',
        'regularization_failed',
        'linear_solve_failed',
        'non_descent',
        'verification_failed',
        'evaluator_exception',
    )
    try:
        status = row['status']
        if (status not in recognized or row['accepted'] != '0' or
                not all(np.isfinite(float(row[k])) for k in ('energy', 'gradient')) or
                float(row['gradient']) < 0 or
                int(row['total_attempts']) < 1 or
                int(row['total_evaluations']) < 1 or
                int(row['total_hessians']) < 0 or
                not any(line.startswith('  what():  zigzag_sequence: equilibrium corrector failed at cycle ')
                        for line in lines[-3:])):
            return evidence
    except (KeyError, ValueError, OverflowError):
        return evidence
    is_timeout = (status == 'time_cap')
    evidence.update(numerical=True, timeout=is_timeout, reason=f'native_{status}_abort', native_report=row)
    return evidence


def sequence_json(config, case, parameters):
    op = copy.deepcopy(case['operation'])
    hardening = copy.deepcopy(config['hardening'])
    op_updates = {}
    for key, val in parameters.items():
        fval = float(val)
        if not np.isfinite(fval):
            raise ValueError(f'Non-finite parameter {key}={val!r}')
        if key in HARDENING_KEYS:
            hardening[key] = fval
        else:
            op_updates[key] = fval
    if 'ortho_top' in op_updates or 'ortho_bottom' in op_updates:
        op.pop('ortho', None)
    op.update(op_updates)
    return {
        'schema_version': 1,
        'units': {'length': 'mm', 'angle': 'deg', 'growth': 'engineering_strain'},
        'defaults': config['sequence_defaults'],
        'hardening': hardening,
        'boundary_conditions': {'enabled': False},
        'toolpaths': [{'id': case['id'], 'repeat': case['repeat'], 'operation': op}],
    }


def command(config, case, sequence_path):
    solver = config['solver']
    args = copy.deepcopy(solver['args'])
    args.update(case.get('solver_args', {}))
    if 'timeout_seconds' in solver and '-native_hybrid_seconds' not in args:
        args['-native_hybrid_seconds'] = float(solver['timeout_seconds'])
    args.update({
        '-cycle_file': str(sequence_path),
        '-sequence_solve_mode': solver['solve_mode'],
        '-h_total': config['sheet']['thickness_mm'] / 1000.0,
        '-growth_type': 'zigzag_sequence',
        '-nsteps': 1,
    })
    result = list(solver.get('command_prefix', [])) + [str(resolve(solver['executable']))]
    for key, value in args.items():
        result += [key, str(value).lower() if isinstance(value, bool) else str(value)]
    return result


def _extract_threads(args):
    for i in range(len(args) - 1):
        if args[i] == '-hessian_threads':
            return str(args[i + 1])
    return os.environ.get('OMP_NUM_THREADS', '8')


def launch(args, cwd, timeout, heartbeat_seconds=30, *, solver_environment=None):
    if solver_environment is None:
        threads = _extract_threads(args)
        solver_environment = dict(
            os.environ,
            BLIS_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            NUMEXPR_NUM_THREADS='1',
            OMP_NUM_THREADS=str(threads),
            OMP_DYNAMIC='FALSE',
        )
        for key in ('BLIS_JC_NT', 'BLIS_PC_NT', 'BLIS_IC_NT', 'BLIS_JR_NT', 'BLIS_IR_NT'):
            solver_environment.pop(key, None)
    heartbeat_seconds = float(heartbeat_seconds)
    if heartbeat_seconds <= 0 or not np.isfinite(heartbeat_seconds):
        raise ValueError('heartbeat_seconds must be positive and finite')
    started = time.monotonic()
    with open(cwd / 'solver.log', 'wb') as log:
        proc = subprocess.Popen(
            args, cwd=cwd, env=solver_environment, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        message('SOLVER', f'PID={proc.pid}; log={cwd / "solver.log"}')
        try:
            while True:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise SolverProcessFailure(
                        f'Solver exceeded {timeout}s: {cwd}/solver.log',
                        {
                            'numerical': False,
                            'reason': 'controller_elapsed_cap',
                            'timeout': True,
                            'limit_seconds': timeout,
                            'elapsed_seconds': time.monotonic() - started,
                        },
                    )
                try:
                    code = proc.wait(timeout=min(heartbeat_seconds, remaining))
                    break
                except subprocess.TimeoutExpired:
                    message('SOLVER', f'PID={proc.pid}; elapsed={time.monotonic() - started:.0f}s; ' + latest_status(cwd))
        except BaseException as error:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if isinstance(error, SolverProcessFailure):
                error.evidence['return_code'] = proc.returncode
                save_json(cwd / 'termination.json', error.evidence)
            raise
    message('SOLVER', f'exit={code}; elapsed={time.monotonic() - started:.1f}s')
    if code != 0:
        evidence = termination_evidence(code, cwd)
        save_json(cwd / 'termination.json', evidence)
        raise SolverProcessFailure(f'Solver exit code {code}: {cwd}/solver.log', evidence)


def validate_mesh_topology(mesh, st_faces):
    """Reject missing/mixed cells and require exact native triangle connectivity."""
    if mesh.GetNumberOfCells() != len(st_faces):
        raise SolverFailure(f'Cell count mismatch: mesh {mesh.GetNumberOfCells()} vs state {len(st_faces)}')
    if mesh.GetNumberOfPolys() != len(st_faces):
        raise SolverFailure('VTP mesh must contain only triangle polygons matching the native faces')
    polys = mesh.GetPolys()
    if polys is None or polys.GetData() is None:
        raise SolverFailure('Missing VTP polygon connectivity')
    polys_data = vtk_to_numpy(polys.GetData())
    if polys_data.ndim != 1 or polys_data.size != 4 * len(st_faces):
        raise SolverFailure('Malformed VTP triangle connectivity length')
    cells = polys_data.reshape(-1, 4)
    if not np.all(cells[:, 0] == 3):
        raise SolverFailure('VTP polygons must all be triangles')
    if not np.array_equal(cells[:, 1:], st_faces):
        raise SolverFailure('State faces do not match VTP mesh faces in ordering and connectivity')


def check_output(config, case, folder):
    path = folder / 'sequence_result.json'
    if not path.is_file():
        raise SolverFailure('Missing sequence_result.json')
    m = json.loads(path.read_text())
    count = case['repeat']
    expected_solves = 1 if config['solver']['solve_mode'] == 'final_only' else count
    if m.get('schema_version') != 1 or m.get('completed') is not True or m.get('cycles') != count:
        raise SolverFailure('Incomplete or incompatible sequence manifest')
    if m['equilibrium_solves'] != expected_solves or m['solve_mode'] != config['solver']['solve_mode']:
        raise SolverFailure('Wrong equilibrium schedule')
    if len(m['solves']) != expected_solves or not np.isfinite(m['total_energy']):
        raise SolverFailure('Invalid solve records or energy')
    checks = config['solver']['acceptance']
    requested_backend = config['solver']['args'].get('-equilibrium_solver')
    if requested_backend is not None and m['backend'] != requested_backend:
        raise SolverFailure('Requested equilibrium backend does not match solver output')
    for solve in m['solves']:
        code = solve['return_code']
        if not solve.get('return_code_available', False) or code < 0:
            raise SolverFailure(f'Unacceptable minimizer return code: {code}')
        if m['backend'] != 'native_hybrid':
            raise SolverFailure(f"Unsupported equilibrium backend: {m['backend']!r}")
        proof = solve.get('native_hybrid', {})
        if not isinstance(proof, dict):
            raise SolverFailure('Missing native_hybrid numerical evidence')
        for name in ('verification_evaluations', 'verification_hessians'):
            verification_count = proof.get(name)
            if not isinstance(verification_count, int) or isinstance(verification_count, bool) or verification_count < 1:
                raise SolverFailure('Missing native_hybrid independent verification counts')
        gate = checks.get('max_native_hybrid_gradient_norm')
        if not isinstance(gate, (float, int)) or isinstance(gate, bool) or not np.isfinite(gate) or not 0 < gate <= 1e-13:
            raise SolverFailure('Configure a finite native_hybrid gradient gate in (0, 1e-13]')
        norm = solve['reported_eps']
        raw = proof.get('gradient_norm')
        target = proof.get('gradient_tolerance')
        energy = proof.get('energy')
        for value in (norm, raw, target, energy):
            if not isinstance(value, (float, int)) or isinstance(value, bool) or not np.isfinite(value):
                raise SolverFailure('Missing or nonfinite native_hybrid energy/gradient evidence')
        if (code != 0 or proof.get('accepted') is not True or
                proof.get('termination') != 'gradient_target' or proof.get('curvature') != 'positive_pivots' or
                norm < 0 or norm > gate or raw != norm or not 0 < target <= gate or norm > target or
                proof.get('verification_evaluations', 0) < 1 or proof.get('verification_hessians', 0) < 1):
            raise SolverFailure('Native hybrid numerical acceptance failed')
        mode = config['solver']['args'].get('-native_hybrid_handoff', 'fixed')
        policy = proof.get('handoff_policy')
        if policy is not None and (not isinstance(policy, dict) or policy.get('mode') != mode):
            raise SolverFailure('Native hybrid handoff mode mismatch')
    with open(folder / 'sequence_history.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    if [int(r['cycle']) for r in rows] != list(range(1, count + 1)):
        raise SolverFailure('Growth-history cycle coverage is incomplete')
    if sum(int(r['solved']) for r in rows) != expected_solves:
        raise SolverFailure('Growth history and manifest disagree')

    def safe_mesh(key):
        p = (folder / m[key]).resolve()
        if p.parent != folder.resolve() or not p.is_file():
            raise SolverFailure(f'Invalid {key} path')
        return read_mesh(p, scale=1000.0)

    initial, final = safe_mesh('initial_mesh'), safe_mesh('final_mesh')
    extent = np.ptp(points(initial), axis=0)
    wanted = np.array(config['sheet']['size_mm'])
    if not np.allclose(extent[:2], wanted, rtol=0, atol=0.1) or extent[2] > 0.01:
        raise SolverFailure(f'Initial mesh extent {extent} mm; expected {wanted} mm and flat height. Check lx/ly.')
    for i in range(final.GetCellData().GetNumberOfArrays()):
        data = vtk_to_numpy(final.GetCellData().GetArray(i))
        if not np.isfinite(data).all():
            raise SolverFailure('Nonfinite final cell field')
    return m, remove_solver_rigid_motion(final, initial)


class Evaluator:
    @staticmethod
    def identity_inputs(config):
        """Read and validate identity inputs without creating worker artifacts."""
        expected_reg = {'method': MATERIAL_METHOD, 'metric': 'symmetric', 'require_state_export': True}
        if config.get('registration') != expected_reg:
            raise ValueError(
                'Material-reference surface-to-surface scoring requires registration == '
                "{'method': 'material_reference', 'metric': 'symmetric', 'require_state_export': True}"
            )
        targets = {}
        identity = {
            'config': config,
            'executable': digest(resolve(config['solver']['executable'])),
            'targets': {},
            'python_sources': {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            'environment': {k: os.environ.get(k, '') for k in ['CONDA_PREFIX', 'LD_LIBRARY_PATH']},
        }
        import scipy
        import vtk

        identity['versions'] = {
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'vtk': vtk.vtkVersion.GetVTKVersion(),
        }
        for case in config['cases']:
            p = resolve(case['target'])
            with np.load(p, allow_pickle=False) as data:
                cloud = data['points_mm'].copy()
            if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 10 or not np.isfinite(cloud).all():
                raise ValueError(f'Invalid target cloud {p}')
            sidecar = json.loads(p.with_suffix('.json').read_text())
            if (sidecar['target_sha256'] != digest(p) or
                    sidecar['preprocess'] != config['preprocess'] or
                    sidecar['orientation'] != case.get('scan_orientation', {})):
                raise ValueError(f'Target preparation settings changed: run prepare again for {case["id"]}')
            targets[case['id']] = cloud
            identity['targets'][case['id']] = digest(p)
        return identity, targets

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.base = resolve(self.config.get('output_dir', 'run/calibration'))
        self.base.mkdir(parents=True, exist_ok=True)
        identity, self.target = self.identity_inputs(self.config)
        self.identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def evaluate_parameters(self, values, attempt_id=None):
        """Evaluate a full physical parameter dict (gtop, gbot, ortho_top, ortho_bottom, beta, floor)."""
        parameters = {k: float(v) for k, v in values.items()}
        if attempt_id is not None:
            folder = self.base / 'evaluations' / f'attempt_{attempt_id:04d}'
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f'Attempt directory already exists and is occupied: {folder}')
        else:
            folder = self.base / 'evaluations' / f'{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:10]}'
        folder.mkdir(parents=True, exist_ok=False if attempt_id is not None else True)
        message('EVALUATE', f'{folder}')
        message('PARAMETERS', ', '.join(f'{k}={v:.8g}' for k, v in parameters.items()))
        record = {
            'parameters': parameters,
            'identity': self.identity,
            'directory': str(folder),
            'valid': False,
            'failure_class': None,
            'error': None,
            'cases': [],
            'attempt_id': attempt_id,
        }
        save_json(folder / 'request.json', {'parameters': parameters, 'config': self.config, 'identity': self.identity})
        start = time.monotonic()
        phase = 'infrastructure'
        try:
            for case in self.config['cases']:
                casefolder = folder / f'case_{len(record["cases"]):02d}'
                casefolder.mkdir()
                message('CASE', f"{case['id']}; {casefolder}")
                seq = casefolder / 'sequence.json'
                save_json(seq, sequence_json(self.config, case, parameters))
                args = command(self.config, case, seq)
                save_json(casefolder / 'command.json', args)
                phase = 'solver'
                launch(
                    args,
                    casefolder,
                    self.config['solver']['timeout_seconds'],
                    self.config.get('monitoring', {}).get('heartbeat_seconds', 30),
                )
                phase = 'output_validation'
                message('CHECK', 'Reading meshes and checking solver completion, dimensions and convergence')
                manifest, mesh = check_output(self.config, case, casefolder)
                phase = 'state_validation'
                state_path = casefolder / 'bilayer_zigzag_sequence_native_hybrid_state.json'
                if not state_path.is_file():
                    raise SolverFailure('Missing required state export: bilayer_zigzag_sequence_native_hybrid_state.json')

                st_data = json.loads(state_path.read_text())
                if st_data.get('schema_version') != 1:
                    raise SolverFailure('Invalid state export schema version')
                if st_data.get('units') not in ('metres', 'm'):
                    raise SolverFailure(f"Invalid state export units '{st_data.get('units')}'; expected 'metres'")
                st_ref = np.asarray(st_data.get('reference_positions', []), float)
                if len(st_ref) == 0 or st_ref.ndim != 2 or st_ref.shape[1] != 3:
                    raise SolverFailure('Invalid or empty reference_positions in state export')
                if not np.all(np.isfinite(st_ref)):
                    raise SolverFailure('Non-finite reference_positions in state export')
                mesh_pts = points(mesh)
                if len(st_ref) != len(mesh_pts):
                    raise SolverFailure(f'Vertex correspondence mismatch: state {len(st_ref)} vs mesh {len(mesh_pts)}')
                st_faces = np.asarray(st_data.get('faces', []))
                if len(st_faces) == 0 or st_faces.ndim != 2 or st_faces.shape[1] != 3:
                    raise SolverFailure('Invalid or empty faces in state export')
                if not np.issubdtype(st_faces.dtype, np.integer):
                    raise SolverFailure(f'Faces in state export must contain integer indices, got {st_faces.dtype}')
                if np.any(st_faces < 0) or np.any(st_faces >= len(st_ref)):
                    raise SolverFailure('Face vertex indices out of range in state export')

                validate_mesh_topology(mesh, st_faces)

                st_ref_mm = st_ref * 1000.0
                try:
                    va = reference_dual_areas(st_ref_mm, st_faces)
                except ValueError as exc:
                    raise SolverFailure(str(exc))
                total_area = float(np.sum(va))
                expected_area = float(self.config.get('expected_reference_area_mm2', 60000.0))
                area_tol = float(self.config.get('area_tolerance_rel', 0.01))
                if abs(total_area - expected_area) / expected_area > area_tol:
                    raise SolverFailure(
                        f'Reference area {total_area:.2f} mm^2 deviates from expected {expected_area:.2f} mm^2 by > {area_tol * 100:.1f}%'
                    )

                phase = 'surface_scoring'
                message('COMPARE', 'Material-reference framing and symmetric shared-footprint surface discrepancy')
                metrics, mesh, aligned, distance, closest = score_material_frame(
                    mesh, self.target[case['id']], st_ref_mm, st_faces
                )
                case_rms = float(metrics['rms_symmetric_mm'])
                if not np.isfinite(case_rms) or case_rms < 0.0:
                    raise SolverFailure('Nonfinite or negative symmetric surface RMS metric')

                write_mesh(mesh, casefolder / 'prediction_mm.vtp')
                np.savez_compressed(
                    casefolder / 'comparison.npz',
                    target_mm=aligned,
                    closest_mm=closest,
                    distance_mm=distance,
                )

                message('COMPARE', f'RMS={case_rms:.6g} mm (symmetric shared-footprint surface discrepancy)')
                record['cases'].append({
                    'id': case['id'],
                    'directory': str(casefolder),
                    'metrics': sanitize_for_json(metrics),
                    'manifest': manifest,
                    'case_rms': case_rms,
                    'weight': case.get('weight', 1.0),
                })

            weights = np.array([r['weight'] for r in record['cases']], float)
            errors = np.array([r['case_rms'] for r in record['cases']], float)
            record['objective_mm'] = float(np.sqrt(np.average(errors**2, weights=weights)))
            record['valid'] = True
            record['failure_class'] = None
            record['error'] = None
        except (SolverFailure, OSError, ValueError, KeyError, TypeError) as e:
            record['error'] = str(e)
            if isinstance(e, SolverProcessFailure):
                if e.evidence.get('timeout', False) or e.evidence.get('reason') in ('controller_elapsed_cap', 'native_time_cap_abort'):
                    record['failure_class'] = 'timeout'
                elif e.evidence.get('numerical') is True and phase == 'solver':
                    record['failure_class'] = 'solver'
                else:
                    record['failure_class'] = 'infrastructure'
                record['solver_termination'] = e.evidence
            else:
                record['failure_class'] = 'infrastructure'
            record['failure_phase'] = phase
            record['objective_mm'] = float(self.config.get('optimization', {}).get('failure_penalty_mm', 1e6))

        record['seconds'] = time.monotonic() - start
        record = sanitize_for_json(record)
        save_json(folder / 'result.json', record)
        print(f"{'OK' if record['valid'] else 'FAILED'} objective={record['objective_mm']:.6g} mm  {folder}", flush=True)
        if not record['valid']:
            print(record['error'], flush=True)
        return record
