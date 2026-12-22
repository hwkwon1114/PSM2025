# Bayesian calibration

`calibrate.py` fits the model parameters to measured surface scans with standard batch
Bayesian optimization (BoTorch). One script, one JSON configuration, no prior data.

## Parameters

The growth model has six inputs: layer growth magnitudes `gtop`, `gbot`, orthotropy
coefficients `ortho_top`, `ortho_bottom` (directional growth `g(1 ± o)` along/across the
track), and the repeated-hit multiplier `q(n) = floor + (1 - floor) exp(-beta n)` of the
Voce-type hit-count decay. A configuration splits them into `active` (searched) and `fixed`
parameters.

`config_run1_4d.json` — top/bottom growth and orthotropy, fixed hardening, calibrated on
Run 1 only; Runs 2 and 3 are held-out validation cases:

| Parameter | Bounds | Coordinate |
|---|---|---|
| `gtop` | [5e-5, 1e-3] | log |
| `gbot` | [1e-5, 3e-4] | log |
| `ortho_top` | [-1, 1] | linear |
| `ortho_bottom` | [-1, 1] | linear |
| `beta` | fixed, 0.2231435513 (= ln 1.25) | — |
| `floor` | fixed, 0 | — |

## From scan and mesh to the discrepancy `D_c(θ)`

1. **Scan preprocessing** (`calibration/ewcal/prepare.py`, run once per scan:
   `python -m calibration.ewcal prepare --config calibration/configs/run1.json --scan <raw.stl>`).
   The raw scan triangles are reduced to unique vertices, expressed in the sheet's material
   frame (configured orthonormal basis, or an iterated trimmed principal-component frame),
   centred on the robust in-plane extents and median height, and checked against the nominal
   sheet size. Points within `edge_inset_mm` of the edges and gross height outliers are
   removed, and the remaining points are binned on a `spacing_mm` grid; each accepted cell
   contributes its median point (cells with height MAD above `max_cell_z_mad_mm` are dropped).
   No surface smoothing or reconstruction is applied. The result is the compact target cloud
   `calibration/data/targets/runN.npz` with a JSON sidecar recording its SHA-256 and settings.
2. **Forward solve.** `bin/shell` simulates the prescribed English-wheel toolpath for the
   candidate parameters and exports the equilibrium mid-surface mesh with its reference
   (undeformed) vertices and faces.
3. **Material-reference framing** (`material_frame.py`). The simulated mesh is rotated onto its
   own reference vertices (proper Kabsch rotation, area-weighted centroid removed). The scan
   is centred and levelled onto a flat plane; the simulation is levelled the same way by
   sampling it on the scan's in-plane footprint. No scan-to-model pose is fitted.
4. **Shared-footprint surface discrepancy** (`geometry.py`). The scan points are triangulated
   in-plane without bridging gaps (`shared_footprint_faces`), and the simulated surface is
   sampled at the same footprint using its own connectivity (`sample_mesh_on_shared_footprint`).
   With `d_i` the distance from scan point `i` to the simulated triangle surface, `r_i` the
   distance from the sampled simulation point to the scan triangle surface and `a_i` the
   normalized scan dual-area weights (`compute_shared_footprint_metrics`),

   $$
   D_c = \sqrt{\frac{1}{2}\left[\frac{1}{N}\sum_{i=1}^{N} d_i^2 + \sum_{i=1}^{N} a_i r_i^2\right]} \qquad (\mathrm{mm}).
   $$

   Identical surfaces give zero in both directions.

## Objective

The calibration objective is the equal-weight RMS over the $K$ calibration cases,

$$
J(\boldsymbol{\theta}) = \sqrt{\frac{1}{K}\sum_{c=1}^{K} D_c(\boldsymbol{\theta})^2},
$$

which reduces to $J = D_1$ for the single-case `config_run1_4d.json`.

## Algorithm

1. **Initial design.** `init_points` (8, i.e., `2d`) Latin-hypercube points in the unit hypercube
   (`scipy.stats.qmc.LatinHypercube`, centered-discrepancy optimized, fixed seed).
2. **Surrogate.** `SingleTaskGP` with a Matérn-5/2 ARD kernel and standardized outcome, fitted
   by exact marginal likelihood to `y = -log(J / 1 mm)`.
3. **Acquisition.** Batches of `batch_size` (4) candidates maximize the batch log expected
   improvement (`qLogExpectedImprovement`, best observed `y` as incumbent) with `optimize_acqf`
   (10 restarts, 256 raw samples) over the unit hypercube.
4. **Failed solves.** A candidate whose forward solve fails is kept in the training set with
   `y = min(y_valid) - 1`.
5. **Stopping.** After `bo_evals` (40) evaluations, or earlier, from wave 12 on, when the best `J`
   improved by less than 0.5 % over the last 6 waves.
6. **Validation.** The best parameters are evaluated once on each of `validation_cases`.
7. **Sensitivity diagnostics.** The surrogate is refitted to the final data (all points with
   imputed failures, and valid points only) and its ARD lengthscales are reported, both in
   unit-cube coordinates and as physical spans (decades for log-scaled parameters). A long
   lengthscale indicates a parameter to which `J` is insensitive within its bounds.

## Usage

```bash
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT
python calibration/bo/calibrate.py --config calibration/bo/config_run1_4d.json \
    --output-dir results/run1_4d --binary bin/shell --workers 4 --threads 8
```

Options: `--init-points`, `--bo-evals`, `--batch-size` override the configuration;
`--mesh-res` overrides the case mesh resolution (e.g. `0.05` for a quick coarse check).
With 4 workers × 8 threads on one 32-core node, the default campaign (48 single-case
evaluations: 8 LHS + 40 `qLogEI`) takes roughly 19 minutes (reference run: `0.32 h`, `48/48` valid).

## Reference Run (`config_run1_4d.json`, seed 2026)

| Parameter | Calibrated value | ARD lengthscale (unit, `n = 48` valid) |
|---|---|---|
| `gtop` | `2.450e-4` | `0.295` (`0.38 dec`) |
| `gbot` | `3.649e-5` | `0.884` (`1.31 dec`) |
| `ortho_top` | `-0.599` | `0.250` (`0.50 lin`) |
| `ortho_bottom` | `+1.000` | `3.378` (`6.76 lin`) |

The long ARD lengthscale on `ortho_bottom` (`3.38` unit-cube, `6.76` linear span) indicates
that the Run 1 objective is insensitive to bottom-layer orthotropy within `[-1, 1]`. Symmetric
shared-footprint surface RMS: **Run 1 = `0.629 mm`** (calibration), **Run 2 = `0.810 mm`**
(held-out), **Run 3 = `0.806 mm`** (held-out).

## Output

- `evaluations.jsonl` — one record per candidate: normalized coordinates `x`, physical
  `parameters`, per-case discrepancies `case_rms_mm`, objective `objective_mm`, validity and
  failure class.
- `summary.json` — stopping reason, counts, best candidate, validation results and
  `gp_diagnostics` (ARD lengthscales, output scale, noise).
- `candidates/aNNNN/<case>/` and `validation/<case>/` — solver output and comparison data.
