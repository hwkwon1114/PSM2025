# Bayesian Calibration

Command-line utilities for target scan preparation, single-case evaluation (`calibration.ewcal`), and batch Bayesian optimization (`calibration/bo/calibrate.py`). Formulation and experimental details are described in the accompanying paper.

## Usage

Install the additional Python packages listed in `calibration/requirements.txt`, keep BLAS/BLIS single-threaded, and run from the repository root:

```bash
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT

python -m calibration.ewcal prepare --config calibration/configs/run1.json --scan <raw.stl>
python -m calibration.ewcal evaluate --config calibration/configs/run1.json
python calibration/bo/calibrate.py --config calibration/bo/config_run1_4d.json --output-dir results/run1_4d --binary bin/shell --workers 4 --threads 8
```

Pass `--mesh-res 0.05` to `calibrate.py` for a quick coarse check.

## Outputs

Calibration runs write `evaluations.jsonl`, `summary.json`, `candidates/`, and `validation/` inside `--output-dir`.
