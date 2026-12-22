# Discrete Differential Geometry Shell Solver for Non-Euclidean Bilayer Forming

A C++23 discrete differential geometry (DDG) thin-shell solver for simulating sheet deformation under sequential roller / English-wheel toolpaths, built on van Rees's non-Euclidean bilayer shell theory (van Rees, Vouga & Mahadevan, 2017).

---

## Analytical & Discrete Shell Model

### 1. Bilayer Kinematics & Fundamental Forms
The sheet mid-surface of thickness $h$ is discretized on a structured triangular mesh with vertex positions $\mathbf{x}_i \in \mathbb{R}^3$ and unconstrained edge-director tilt degrees of freedom $\phi_e \in \mathbb{R}$ (`src/libshell/QuadraticForms.hpp`, `src/libshell/ExtendedTriangleInfo.hpp`). For each triangle face with edge vectors $\mathbf{e}_1 = \mathbf{x}_2 - \mathbf{x}_1$ and $\mathbf{e}_2 = \mathbf{x}_0 - \mathbf{x}_2$, the discrete first fundamental form $a \in \mathbb{R}^{2\times 2}$ measures in-plane metric distortion, while the mid-edge-normal second fundamental form $b \in \mathbb{R}^{2\times 2}$ measures curvature using the face heights and tilted edge normals.

### 2. Anisotropic Roller Eigenstrain & Multiplicative Metric Update
The shell is split through its thickness into independent bottom ($b$, $[-h/2, 0]$) and top ($t$, $[0, +h/2]$) half-layers carrying separate target first fundamental forms $\bar{a}_b$ and $\bar{a}_t$ (`src/libshell/DCSConfigurations.hpp`), initialized flat with zero target curvature ($\bar{b} = \mathbf{0}$).

Each time a roller pass $n$ crosses a triangular face at material angle $\theta$ (`src/simulations/SequenceAccumulator.hpp`, `src/libshell/GrowthHelper.hpp`), the face-shared Voce-decay multiplier scales the incremental eigenstrain:

$$
q(n) = f + (1 - f)e^{-\beta n}
$$

producing orthotropic principal engineering-strain increments along and across the rolling direction for each layer $L \in \lbrace b, t \rbrace$:

$$
g_{1,L} = q(n) g_L (1 + o_L), \qquad g_{2,L} = q(n) g_L (1 - o_L)
$$

where $o_L \in [-1, 1]$. With $D_m = [\mathbf{e}_1^0, \mathbf{e}_2^0]$ the flat reference-frame edge matrix and $R(\theta)$ the 2D in-plane rotation, the target metric is updated multiplicatively:

$$
G_L = R(\theta)\mathrm{diag}(1 + g_{1,L}, 1 + g_{2,L})R(\theta)^\top, \qquad T_L = D_m^{-1} G_L D_m, \qquad \bar{a}_L \leftarrow T_L^\top \bar{a}_L T_L
$$

Because the target metrics are updated purely in the material frame (independent of intermediate deformed poses), sequential passes can either be solved after each cycle (`every_cycle`) or accumulated into a single equilibrium solve (`final_only`).

### 3. Three-Term Bilayer Elastic Energy
For each half-layer $L \in \lbrace b, t \rbrace$, the discrete Saint-Venant–Kirchhoff energy integrated analytically through the thickness retains all three bilayer terms (`src/libshell/EnergyHelper_Parametric.hpp`, `src/libshell/MaterialProperties.hpp`, `src/libshell/NativeHybrid/Hessian.hpp`):

$$
E = \sum_{L \in \lbrace b, t \rbrace} \sum_{f} A_f^{(L)} \left[ h_{aa}\mathcal{W}\left(E_a^{(L)}\right) + h_{bb}\mathcal{W}\left(E_b^{(L)}\right) + h_{ab}^{(L)}\mathcal{B}\left(E_a^{(L)}, E_b^{(L)}\right) \right]
$$

where:
- $E_a^{(L)} = \bar{a}_L^{-1} a - I$ is the membrane strain tensor and $E_b^{(L)} = \bar{a}_L^{-1}(b - \bar{b})$ is the bending strain tensor;
- $A_f^{(L)} = \frac{1}{2}\sqrt{\det \bar{a}_L}$ is the target face area;
- $\mathcal{W}(X) = c_1 (\mathrm{tr}(X))^2 + c_2 \mathrm{tr}(X^2)$ and $\mathcal{B}(X, Y) = c_1 \mathrm{tr}(X)\mathrm{tr}(Y) + c_2 \mathrm{tr}(XY)$ with $c_1 = \frac{Y\nu}{2(1-\nu^2)}$ and $c_2 = \frac{Y}{2(1+\nu)}$ (for isotropic modulus $Y$ and Poisson's ratio $\nu$);
- $h_{aa} = h/8$, $h_{bb} = h^3/24$, and the opposite-sign membrane–bending cross-coupling weights are $h_{ab}^{(b)} = +h^2/8$ and $h_{ab}^{(t)} = -h^2/8$.

In unconstrained free-sheet equilibrium, the global scale $Y$ cancels out and only $\nu$ and the thickness $h$ enter the shape.

### 4. Nonlinear Equilibrium Solver (`native_hybrid`)
The solver minimizes $E(\mathbf{x}, \boldsymbol{\phi})$ over the unconstrained sheet (quotienting out the 6 rigid-body modes via a cached rigid-body gauge) in a compact C++23 codebase (~10.5k lines across `src/` and `external/hlbfgs/`, zero TBB/Triangle dependencies):
- **Hybrid L-BFGS + Sparse Newton**: OpenMP-parallel L-BFGS warmup (`external/hlbfgs/`) transitions via gradient-cost adaptive handoff (with an unconditional fallback at `-native_hybrid_warmup_attempts`) into exact sparse Newton using a fused single-pass bilayer `TinyAD` Hessian and supernodal positive-definite Cholesky factorization (`SuiteSparse/CHOLMOD`).
- **Robust Continuation**: Combines flat-state symmetry breaking, guarded secant prediction, adaptive load-step bisection cutback, and warm-started Levenberg–Marquardt diagonal shifts for saddle traversal.
- **Strict Verification**: Every accepted equilibrium checks $\lVert\nabla E\rVert \le 5 \times 10^{-14}$ (normalized units) and positive pivots via cached CHOLMOD factorization (`EndpointCheck::inspectWithCache`).

---

## Installation & Build

### 1. Environment Setup
All compilers and C++ dependencies are provided by `conda-forge`:

```bash
conda env create -f environment.yml
conda activate psm2025-zigzag
```

Platform notes:
- **Linux (`x86_64` / `aarch64`)**: supported directly via `environment.yml`.
- **macOS (Intel & Apple Silicon)**: supported via `environment.yml` (`clang++` + `llvm-openmp`). Outside conda, install `libomp` via Homebrew and pass `-DOpenMP_ROOT=$(brew --prefix libomp)` to `cmake`.
- **Windows**: use WSL2 (Ubuntu) and follow the Linux instructions.
- Keep **Eigen at `3.4`** (`environment.yml` pins it); Eigen 5.x is not supported.
- The first CMake configure fetches `libigl` at a pinned commit and requires internet access.
- Outside conda, required dependencies are a C++23 compiler (gcc >= 12 or clang >= 16), CMake >= 3.24, Ninja, Eigen 3.4, SuiteSparse (CHOLMOD), VTK >= 9.2, `nlohmann_json`, and OpenMP.

### 2. Building the Solver
```bash
cmake -B build_cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_cmake --target shell -j 8
```

This builds `./bin/shell`. Release builds optimize for the host CPU (`-march=native` / `-mcpu=native`); pass `-DSHELL_NATIVE_ARCH=OFF` for a portable binary. On machines with limited RAM, lower `-j` (e.g., `-j 4`).

---

## Running Simulations

Keep BLAS/BLIS single-threaded so linear-algebra threads do not contend with OpenMP Hessian assembly:

```bash
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT

./bin/shell \
  -sim bilayer_growth \
  -case custom \
  -geometry rectangle \
  -lx 0.1 -ly 0.15 \
  -res 0.01 \
  -h_total 0.00077 \
  -growth_type zigzag_sequence \
  -cycle_file path/to/sequence.json \
  -sequence_solve_mode final_only \
  -equilibrium_solver native_hybrid \
  -equilibrium_grad_tol 5e-14 \
  -native_hybrid_handoff adaptive \
  -native_hybrid_warmup_attempts 1500 \
  -native_hybrid_grad_tol 5e-14 \
  -native_hybrid_seconds 3600 \
  -native_hybrid_export_state true \
  -sequence_adaptive true \
  -hessian_threads 8
```

Shared solver defaults live in `calibration/configs/default_adaptive_cutback.json`.

### Key Solver Arguments

| Argument | Description | Recommended |
|---|---|---|
| `-sim` | Simulation driver | `bilayer_growth` |
| `-geometry` | Reference domain geometry | `rectangle` |
| `-lx`, `-ly` | Half-dimensions of rectangular sheet (m) | e.g. `0.1`, `0.15` (200 x 300 mm) |
| `-h_total` | Sheet thickness (m) | e.g. `0.00077` (0.77 mm) |
| `-res` | Mesh size ratio (`edge = 2 * lx * res`) | `0.01` (~2 mm), `0.02` (~4 mm) |
| `-growth_type` | Growth schedule mode | `zigzag_sequence` |
| `-cycle_file` | Path to toolpath JSON | `sequence.json` |
| `-sequence_solve_mode` | Equilibrium solve cadence | `final_only` or `every_cycle` |
| `-equilibrium_solver` | Nonlinear equilibrium solver | `native_hybrid` |
| `-equilibrium_grad_tol` | Normalized gradient convergence tolerance | `5e-14` |
| `-native_hybrid_handoff` | L-BFGS-to-Newton transition strategy | `adaptive` |
| `-hessian_threads` | OpenMP threads for Hessian assembly | `4`–`8` |

---

## Toolpath Sequence Format (`sequence.json`)

```json
{
  "schema_version": 1,
  "units": {
    "length": "mm",
    "angle": "deg",
    "growth": "engineering_strain"
  },
  "hardening": {
    "model": "voce_decay",
    "history_variable": "hit_count",
    "beta": 0.2231435513142097,
    "floor": 0.0,
    "scope": "face_shared",
    "count_rule": "plastic_hits"
  },
  "boundary_conditions": {
    "enabled": false
  },
  "toolpaths": [
    {
      "id": "pass_1",
      "repeat": 29,
      "operation": {
        "type": "zigzag",
        "lv_mm": 130.0,
        "alpha_deg": -1.0,
        "n_strips": 68,
        "width_mm": 2.0,
        "shift_uv_mm": [0.0, 0.0],
        "shift_frame": "material",
        "rotation_deg": 0.0,
        "gtop": 0.000245,
        "gbot": 3.65e-05,
        "ortho_top": -0.6,
        "ortho_bottom": 0.0
      }
    }
  ]
}
```

### Parameter Definitions
- **`hardening`**:
  - `beta` ($\beta$): exponential hit-count decay rate per pass ($\text{hit}^{-1}$).
  - `floor` ($f$): asymptotic residual growth factor ($0 \le f \le 1$); `1.0` disables decay.
- **`operation`**:
  - `lv_mm`: stroke length in mm.
  - `alpha_deg`: strip raster angle relative to the transverse axis (deg).
  - `n_strips`: number of parallel strips in the pass.
  - `width_mm`: effective strip width / spacing (mm).
  - `shift_uv_mm`, `rotation_deg`: optional in-plane translation (mm) and rotation (deg) in the material frame.
  - `gtop`, `gbot`: base engineering-strain amplitude in the top and bottom layers.
  - `ortho_top`, `ortho_bottom`: layer orthotropy coefficient in $[-1, 1]$ controlling $g(1 \pm o)$ along/across the rolling path.

---

## Coordinate Conventions

- **Internal Solver Coordinates**: $(u, v, h)$ (columns of `positions` in the exported state JSON), where $(u, v)$ are in-plane material reference coordinates and $h$ is out-of-plane height.
- **Public Sheet Axes**: width $x = u$, height $y = h$ (vertical displacement; height residual is $\Delta y$), and length/feed $z = v + 65\text{ mm}$.

---

## Solver Outputs

Each run writes:
- `bilayer_zigzag_sequence_cycle_XXX_final.vtp`: VTK PolyData deformed mesh with face attributes (`gauss`, `mean`, `total_hit_count`; openable in ParaView).
- `bilayer_zigzag_sequence_native_hybrid_state.json`: vertex positions, reference positions, triangle connectivity, `material_uv`, and convergence proof (`energy`, `gradient_norm`, `termination`, `curvature`).
- `sequence_result.json`, `sequence_history.csv`, `sequence_convergence.csv`, and `bilayer_zigzag_sequence_summary.csv`: run manifest and equilibrium diagnostics.

---

## Repository Layout

```text
.
├── src/                C++23 DDG thin-shell solver (libshell + shell CLI)
├── cmake/              CMake helper modules
├── external/           Minimal bundled dependencies (TinyAD, HLBFGS)
├── calibration/        Bayesian calibration & default solver config (see calibration/bo/README.md)
├── CMakeLists.txt      CMake build configuration (builds bin/shell)
├── environment.yml     Conda-forge environment for C++ build and Python dependencies
└── LICENSE             BSD 3-Clause License
```

---

## References

- W. M. van Rees, E. Vouga, and L. Mahadevan, *"Growth patterns for shape-shifting elastic bilayers,"* *PNAS*, 114(43):11303–11308, 2017 (`doi:10.1073/pnas.1709025114`).
- C. Weischedel, M. Wardetzky, and E. Grinspun, *"A discrete geometric view on shear-deformable shell models,"* 2012.
- V. Sushitskii, W. M. van Rees, M. Lévesque, and F. P. Gosselin, *"Determination of optimal shot peen forming patterns using the theory of non-Euclidean plates,"* *ASME J. Manuf. Sci. Eng.*, 145(3):031006, 2023 (`doi:10.1115/1.4056072`).

---

## License

This project is licensed under the BSD 3-Clause License. See [LICENSE](LICENSE) for details.
