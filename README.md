<div align="center">

# 🛰️ Sun–Earth L1 Space Sunshade Study

**Can a giant sunshade parked between the Sun and Earth cool the planet — and what would it actually take to build and keep it there?**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-38BDF8?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Physics Validation](https://img.shields.io/badge/validation-60%20physics%20tests-34D399?style=flat-square)](tests/)
[![Interactive App](https://img.shields.io/badge/Mission%20Control-Streamlit%20%2B%20Plotly-FB7185?style=flat-square)](app.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-FBBF24?style=flat-square)](LICENSE)

<br />

<img src="figures/anim_01_orbital_mechanics.gif" alt="Animated Sun-Earth L1 Space Sunshade CR3BP Orbit and Saddle Instability" width="100%" />

*Every curve and frame above is solved from first-principles physics (`DOP853` CR3BP integrator, limb-darkened penumbra quadrature, 0-D / 1-D climate models) and validated against [Angel (2006)](https://doi.org/10.1073/pnas.0608163103).*

</div>

---

## The Whole Study in 4 Plain-English Answers

| Question | What the Physics Says | Headline Number |
| :--- | :--- | :--- |
| **1. Where does it sit?** | Sunlight pushes on the shade like wind on a sail, shifting its balance point **625,000 km closer to the Sun** than classical $L_1$ — and any tiny drift doubles every ~16 days without active station keeping. | **2.12 Gm** from Earth *(vs. 1.50 Gm classical $L_1$)* |
| **2. Does it cause an eclipse?** | **No.** Because the Sun is a finite $0.53^\circ$ disk, the shadow smears into an **8,091 km** penumbra wider than Earth itself — dimming sunlight by at most **2.7%** (imperceptible to the human eye). | **2.74%** peak dimming *(zero umbra)* |
| **3. Does it cleanly undo CO₂?** | **No.** A shade cuts sunlight mostly in the tropics while $\text{CO}_2$ warms uniformly — leaving **warmer poles** and **over-cooled tropics**. Worse, if the shade ever fails, warming snaps back **13.9× faster**. | **+0.41 K** poles / **−0.21 K** equator · **1.12 K/dec** shock |
| **4. What would it take to launch?** | Even with Angel's lightweight refractive flyers ($5.6\;\text{g/m}^2$), blocking $1.8\%$ of sunlight requires **5.07 million km²** (~1.5× the area of India) and **28.4 million tonnes** in deep space. | **~284,000** Starship flights *(78 launches/day for 10 years)* |

---

## Visual Walkthrough

### 1. Orbital Dynamics — Sunlight Pushes the Shade Outward & L1 Is Unstable

> **Key insight:** A lightweight sunshade cannot stay at classical $L_1$ (`1.50 Gm`). Solar radiation pressure reduces the Sun's pull by $(1 - \beta)$, pushing the baseline flyer out to **`2.12 Gm`**. Worse, $L_1$ is a gravitational saddle point: a tiny `1 km` error explodes to `> 4,500 km` in 200 days unless flyers perform active station keeping (where even a `1%` reflectivity jitter multiplies yearly $\Delta v$ by **~900×**, from `0.04` to `37.1 m/s/yr`).

<details>
<summary><b>View static high-res CR3BP & Lyapunov orbit plots + validation metrics</b></summary>
<br />

![CR3BP SRP Equilibrium and Planar Lyapunov Orbits](figures/01_cr3bp_srp_lyapunov.png)

- **Classical Sun–(Earth+Moon) $L_1$:** `1,497,623 km` (e-folding time `22.95 days`)
- **Jacobi constant conservation (`DOP853` over 1 full year):** drift `< 1e-11`
- **Planar Lyapunov orbits:** single-shooting STM differential correction converged to `< 1e-12` (`176.4 d` at classical $L_1$, `240.9 d` at baseline SRP $\beta = 0.0273$)

</details>

---

### 2. Shadow Optics — No Total Eclipse, Just a Faint Moving Penumbra

> **Key insight:** Because the Sun isn't a point source, a shade at $L_1$ **cannot** cast a dark umbra onto Earth (its full-shadow cone ends well before reaching us). Instead, it casts a soft **8,091 km penumbra** across the entire sunlit face of Earth. As the Moon tugs Earth `±4,671 km` around the Earth–Moon barycentre every month, the shadow sweeps gently across the globe — cutting average efficiency from `~0.88` (on-axis) down to **`0.683`** (reproducing Angel 2006's `0.68`).

<img src="figures/anim_02_penumbra_eclipse.gif" alt="Animated 2D Limb-Darkened Penumbra Sweeping Across Earth Over a Lunar Month" width="100%" />

<details>
<summary><b>View static efficiency-vs-distance curve & radial dimming profile</b></summary>
<br />

![Finite-Disk Blocking Efficiency and Penumbra Dimming Profile](figures/02_penumbra_optics.png)

- **Monthly-mean blocking efficiency:** `0.690` at 1.5 Gm (Angel 2006: `0.68`) · `0.248` at 3.0 Gm (Angel 2006: `0.25`)
- **Required shade area at 1.5 Gm ($f = 1.8\%$):** `3.36 million km²` (Angel 2006: `3.4 million km²`)
- **Peak dimming anywhere on Earth:** `2.74%` (uniformly mild across the disk)

</details>

---

### 3. Climate Response — Uneven Cooling & Termination Shock Risk

> **Key insight:** Watch the live thermal globe below between **Year 50 and Year 100**: even when the sunshade restores Earth's **global average** temperature perfectly back to pre-industrial (`0.00 K`), **the tropics are over-cooled (`−0.21 K`, blue) while the poles remain warmer (`+0.41 K`, red)**. Then at **Year 100**, if the shade fails while $\text{CO}_2$ is still at `560 ppm`, the planet experiences **termination shock** — snapping back at **`1.12 K/decade` (13.9× faster than unshaded warming)**.

<img src="figures/anim_03_climate_termination_shock.gif" alt="Animated 150-Year Climate Simulation with Live 1D Thermal Globe and Termination Shock" width="100%" />

<details>
<summary><b>View static 0-D EBM scenarios & 1-D Budyko–Sellers latitude profile</b></summary>
<br />

![0-D Climate Scenarios and 1-D Latitude Residual](figures/03_climate_response.png)

- **Shade fraction to cancel $2\times\text{CO}_2$ (`280 → 560 ppm`):** `1.56%` ($F_{2\times\text{CO}_2} = 3.708\;\text{W/m}^2$, independent of climate feedback strength)
- **Calibrated effective emissivity:** `0.6105` (pure Planck baseline sensitivity `1.12 K`, optional feedback mode `3.0 K`)
- **Honest scope caveat:** Fixed albedo isolates geometric forcing mismatch; clouds, ocean circulation, seasons, and ice–albedo feedbacks are intentionally excluded (see [docs/background.md](docs/background.md)).

</details>

---

### 4. Engineering Reality — Why "Lighter" Can Actually Be *Heavier*

> **Key insight:** Look at the red reflective-foil curve ($Q = 1$) below: making a reflective mirror **lighter** than `~40 g/m²` actually **increases total mass**! Why? Solar radiation pressure blasts ultra-light mirrors so far sunward that their shadow efficiency collapses faster than their density drops. That is why Angel (2006) favored **low-reflectivity refractive flyers ($Q \approx 0.10$)** over mirrors.

![Coupled Mass Trade-Off and Sensitivity Elasticity](figures/04_mass_sensitivity_budget.png)

#### Verified Benchmark Table vs. Angel (2006) (`f = 1.8%` insolation reduction)

| Shade Concept | Reflectivity $Q$ | Density $\sigma$ | Equilibrium $d$ | Efficiency $\varepsilon$ | Shade Area | Computed Mass | Angel (2006) | Starship Flights *(self / chem)* | 10-Yr Build Cadence *(self)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ultra-light flyer** | `0.032` | `2.5 g/m²` | `1.91 Gm` | `0.525` | `4.37 M km²` | **10.9 Mt** | `11 Mt` | `109k` / `227k` | **30 / day** |
| **Baseline flyer** | `0.100` | `5.6 g/m²` | `2.12 Gm` | `0.452` | `5.07 M km²` | **28.4 Mt** | `27 Mt` | `284k` / `590k` | **78 / day** |
| **Early glass screen** | `0.080` | `30.0 g/m²` | `1.57 Gm` | `0.655` | `3.50 M km²` | **105.1 Mt** | `100 Mt` | `1.05M` / `2.18M` | **288 / day** |
| **Reflective foil** | `1.000` | `40.0 g/m²` | `2.48 Gm` | `0.350` | `6.57 M km²` | **262.7 Mt** | `270 Mt` | `2.63M` / `5.46M` | **719 / day** |

---

## Interactive Mission Control App (`app.py`)

Want to drag sliders for target cooling $f$, areal density $\sigma$, reflectivity $Q$, lunar wobble day, and failure year in real time? Launch the built-in **Streamlit + Plotly Mission Control** dashboard:

```bash
git clone https://github.com/nadiw1245/l1-sunshade-study.git
cd l1-sunshade-study
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[app,dev]"
streamlit run app.py
```

### Reproduce Every Number, Figure & Animation from CLI

```bash
# Run all 60 physics conservation, benchmark & animation tests
pytest -q

# Regenerate results/study_summary.json, 4 static plots, AND all 3 animated GIFs
python scripts/run_study.py --animations
```

---

## Repository Architecture

```text
l1-sunshade-study/
├── app.py                        # Interactive Streamlit + Plotly Mission Control dashboard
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
│   ├── run_study.py              # End-to-end CLI generating JSON metrics & static plots
│   └── generate_animations.py    # Physics-driven dark-observatory GIF animation engine
├── figures/                      # 3 animated GIFs + 4 dark-observatory 200-DPI PNGs
├── results/study_summary.json    # Verified machine-readable outputs
├── docs/background.md            # Complete equations, caveats, vehicle specs & citations
└── tests/                        # 60 automated physics & integration tests
```

---

## Further Reading & License

- Full mathematical derivations, explicit modelling caveats, launch operator sources, and bibliography: **[docs/background.md](docs/background.md)**
- Citation metadata: **[CITATION.cff](CITATION.cff)**
- License: **[MIT License](LICENSE)**
