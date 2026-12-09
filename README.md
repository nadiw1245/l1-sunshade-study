# Sun–Earth $L_1$ Space Sunshade Study

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1B365D.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/validation-59%20physics%20tests-008080.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569.svg)](LICENSE)

First-principles computational physics study of a space-based solar radiation management (SRM) sunshade stationed near the Sun–Earth $L_1$ Lagrange point. Every design metric—equilibrium distance, penumbra blocking efficiency, required shade area, climate response, total mass, and launch count—is derived directly from coupled physical models and validated against published benchmarks ([Angel 2006](https://doi.org/10.1073/pnas.0608163103), [Sanchez & McInnes 2015](https://doi.org/10.1016/j.actaastro.2015.05.004), [Myhre et al. 1998](https://doi.org/10.1029/98GL01908)).

---

## Key Scientific Findings

| Phase | Metric | Computed Result | Reference / Verification |
| :--- | :--- | :---: | :--- |
| **1. Dynamics** | Classical Sun–(Earth+Moon) $L_1$ distance | **1,497,623 km** | ~1.50 Gm (within 0.2%) |
| **1. Dynamics** | Classical $L_1$ unstable e-folding time | **22.95 days** | Saddle $\times$ centre linearisation |
| **1. Dynamics** | Jacobi constant drift over 1 yr (`DOP853`) | **$< 10^{-11}$** | Symplectic conservation check |
| **1. Dynamics** | Station-keeping $\Delta v$ (quiet vs. 1% $\beta$ noise) | **0.04 vs. 37.14 m/s/yr** | SRP uncertainty dominates $\Delta v$ |
| **2. Optics** | Monthly-mean blocking efficiency at 1.5 / 3.0 Gm | **0.690 / 0.248** | Angel (2006): 0.68 / 0.25 |
| **2. Optics** | Required area at 1.5 Gm for $f = 1.8\%$ | **3.36 million km²** | Angel (2006): 3.4 million km² |
| **2. Optics** | Peak local dimming on Earth's disk | **2.74%** | Faint global penumbra (no umbra) |
| **3. Climate** | Shade fraction cancelling $2\times\text{CO}_2$ (280 → 560 ppm) | **1.56%** | $F_{2\times\text{CO}_2} = 3.708\;\text{W/m}^2$ |
| **3. Climate** | Termination shock peak warming rate | **1.12 K/decade** | **13.9$\times$** faster than unshaded baseline |
| **3. Climate** | 1-D Budyko–Sellers residual pattern ($2\times\text{CO}_2$ + shade) | **+0.41 K poles / −0.21 K equator** | Uneven latitudinal cancellation |
| **4. Engineering** | Baseline refractive flyer mass ($Q=0.10,\;\sigma=5.6\;\text{g/m}^2$) | **28.4 Mt** | Angel (2006): ~27 Mt (~284k Starship flights) |

---

## Coupled Physics Results

### Phase 1 — Sun–Earth CR3BP with Solar Radiation Pressure & Lyapunov Orbits
Solar radiation pressure reduces effective solar gravity by $(1 - \beta)$ where $\beta = Q\sigma^*/\sigma$ ($\sigma^* \approx 1.53\;\text{g/m}^2$), pushing the collinear equilibrium sunward from classical $L_1$ (1.50 Gm) to **2.12 Gm** for the baseline flyer ($\beta = 0.0273$). Planar Lyapunov orbits are converged via single-shooting differential correction with state-transition matrices to residual $< 10^{-12}$.

![CR3BP SRP Equilibrium and Planar Lyapunov Orbits](figures/01_cr3bp_srp_lyapunov.png)

### Phase 2 — Finite-Disk, Limb-Darkened Penumbra Optics
Because the Sun subtends $0.533^\circ$ (angular radius $\theta_s = R_\odot / D$), an $L_1$ shade casts a broad, faint penumbra across the entire sunlit face of Earth ($R_{\text{pen}} \approx 8{,}091\;\text{km} > R_E = 6{,}371\;\text{km}$) with **no total-eclipse umbra**. Averaging over Earth's monthly $\pm 4{,}671\;\text{km}$ wobble around the Earth–Moon barycentre reproduces Angel (2006)'s efficiencies at 1.5 Gm and 3.0 Gm.

![Finite-Disk Blocking Efficiency and Penumbra Dimming Profile](figures/02_penumbra_optics.png)

### Phase 3 — Zero-Dimensional & 1-D Latitude Energy Balance Climate Models
Left: Integrating the calibrated ocean-mixed-layer EBM across four pathways highlights **termination shock**—instantaneous shade failure after 70 years causes warming at **1.12 K/decade** ($13.9\times$ the unshaded trajectory). Right: In the steady-state 1-D diffusive Budyko–Sellers model, restoring global-mean temperature under $2\times\text{CO}_2$ leaves **polar residual warming (+0.41 K)** and **tropical over-cooling (−0.21 K)**.

![0-D Climate Scenarios and 1-D Latitude Residual](figures/03_climate_response.png)

### Phase 4 — Coupled Mass, Launch & Sensitivity Budget
For reflective shades ($Q = 1$), reducing areal density $\sigma$ below $\sim 40\;\text{g/m}^2$ **increases** total mass because radiation pressure pushes the equilibrium sunward faster than the film lightens, shrinking blocking efficiency $\varepsilon(d)$. One-at-a-time logarithmic elasticity analysis confirms insolation target $f$ ($+1.00$), SRP efficiency $Q$ ($+0.58$), and areal density $\sigma$ ($+0.41$) dominate total mass.

![Coupled Mass Trade-Off and Sensitivity Elasticity](figures/04_mass_sensitivity_budget.png)

### Validation Against Angel (2006) Design Points ($f = 1.8\%$)

| Concept | $Q$ | $\sigma$ [g/m²] | $\beta$ | $d_{\text{eq}}$ [Gm] | $\varepsilon$ | Area [M km²] | Computed Mass | Angel (2006) | Starship (self / chem) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Early glass screen | 0.080 | 30.0 | 0.0041 | 1.569 | 0.655 | 3.50 | **105.1 Mt** | 100 Mt | 1.05M / 2.18M |
| Baseline refractive flyer | 0.100 | 5.6 | 0.0273 | 2.124 | 0.452 | 5.07 | **28.4 Mt** | 27 Mt | 284k / 590k |
| Ultra-light flyer | 0.032 | 2.5 | 0.0196 | 1.909 | 0.525 | 4.37 | **10.9 Mt** | 11 Mt | 109k / 227k |
| Reflective foil | 1.000 | 40.0 | 0.0383 | 2.482 | 0.350 | 6.57 | **262.7 Mt** | 270 Mt | 2.63M / 5.46M |

---

## Repository Structure

```text
l1-sunshade-study/
├── src/
│   ├── constants.py              # CODATA / IAU nominal SI physical constants
│   ├── dynamics/
│   │   ├── cr3bp.py              # Sun–Earth CR3BP + SRP, L1 solvers, Lyapunov orbits
│   │   └── stationkeeping.py     # Impulsive Monte-Carlo & delta-beta control budgets
│   ├── optics/
│   │   └── shadow.py             # Limb-darkened finite-disk penumbra quadrature
│   ├── climate/
│   │   ├── ebm.py                # Calibrated 0-D global energy balance model
│   │   ├── scenarios.py          # 4 deployment & termination-shock pathways
│   │   └── latitude.py           # 1-D diffusive Budyko–Sellers latitude model
│   └── engineering/
│       └── budget.py             # Coupled mass, launch-vehicle & elasticity budget
├── scripts/
│   └── run_study.py              # End-to-end CLI producing JSON metrics & 4 PNG figures
├── tests/                        # 59 physics, conservation & integration unit tests
├── docs/
│   └── background.md             # Equations, assumptions, launch operator notes & citations
├── figures/                      # Rendered 200-DPI publication plots
└── results/
    └── study_summary.json        # Machine-readable verified simulation outputs
```

---

## Quickstart

```bash
git clone https://github.com/nadiw1245/l1-sunshade-study.git
cd l1-sunshade-study
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install numpy scipy matplotlib pytest
```

### Run the Complete Physics Validation Suite
```bash
pytest -q
```

### Regenerate All Figures and Summary Metrics
```bash
python scripts/run_study.py
```

---

## Physics Background & References

See [docs/background.md](docs/background.md) for the complete mathematical derivations, explicit modelling caveats (e.g., fixed albedo without ice–albedo feedback, Planck-only vs. optional feedback sensitivity), launch-vehicle LEO payload sources, and bibliography.

## License

Released under the [MIT License](LICENSE).
