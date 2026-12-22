# Non-Euclidean Bilayer Shell Solver

A C++23 discrete differential geometry (DDG) thin-shell solver and Bayesian calibration pipeline for sequential roller / English-wheel sheet forming. Model formulation, numerical methods, and validation results are described in the accompanying paper.

## Setup & Build

Supported on Linux, macOS, and Windows (via WSL2). All dependencies are provided via `conda-forge`:

```bash
conda env create -f environment.yml
conda activate psm2025-zigzag
cmake -B build_cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_cmake --target shell -j 8
```

Pass `-DSHELL_NATIVE_ARCH=OFF` for a portable binary; outside conda on macOS, pass `-DOpenMP_ROOT=$(brew --prefix libomp)` to `cmake`.

## Running the Solver

Keep BLAS/BLIS single-threaded so linear-algebra threads do not contend with OpenMP:

```bash
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT

./bin/shell -sim bilayer_growth -case custom -geometry rectangle -lx 0.1 -ly 0.15 -res 0.01 -h_total 0.00077 -growth_type zigzag_sequence -cycle_file path/to/sequence.json -sequence_solve_mode final_only -equilibrium_solver native_hybrid -equilibrium_grad_tol 5e-14 -native_hybrid_handoff adaptive -native_hybrid_warmup_attempts 1500 -native_hybrid_grad_tol 5e-14 -native_hybrid_seconds 3600 -native_hybrid_export_state true -sequence_adaptive true -hessian_threads 8
```

Case and solver configuration files live in `calibration/configs/`; for target preparation and Bayesian calibration usage, see [calibration/bo/README.md](calibration/bo/README.md).

## Repository Layout

```text
.
├── src/                C++23 DDG thin-shell solver (libshell + shell CLI)
├── cmake/              CMake helper modules
├── external/           Bundled third-party dependencies (TinyAD, HLBFGS)
├── calibration/        Scan preparation, evaluation, and Bayesian calibration
├── CMakeLists.txt      CMake build configuration (builds bin/shell)
├── environment.yml     Conda-forge environment definition
└── LICENSE             BSD 3-Clause License
```

## License

Project code in `src/`, `cmake/`, and `calibration/` is licensed under the BSD 3-Clause License (see [LICENSE](LICENSE)). Bundled third-party code in `external/` retains its upstream licenses (`external/tinyad/LICENSE` under MIT; see headers in `external/hlbfgs/`).
