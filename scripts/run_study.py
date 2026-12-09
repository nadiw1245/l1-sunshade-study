"""End-to-end reproducible simulation runner and publication figure generator.

Executes all four phases of the L1 Sunshade Study:
  1. Sun-Earth CR3BP dynamics with solar radiation pressure (SRP) & Lyapunov orbits
  2. Finite-disk, limb-darkened shadow optics & penumbra dimming profile
  3. Zero-dimensional EBM climate scenarios (incl. termination shock) & 1-D latitude model
  4. Coupled mass, launch-vehicle, and sensitivity elasticity engineering budget

Usage:
    python scripts/run_study.py
    python scripts/run_study.py --output-dir out --no-plots
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import constants as k
from src.climate import ebm, latitude, scenarios
from src.dynamics import cr3bp, stationkeeping as sk
from src.engineering import budget
from src.optics import shadow

# Sleek dark-observatory aerospace palette (matches animated figures)
PALETTE = {
    "bg_fig": "#070B14",
    "bg_ax": "#0D1322",
    "edge": "#26334D",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "navy": "#38BDF8",
    "teal": "#34D399",
    "amber": "#FBBF24",
    "crimson": "#FB7185",
    "slate": "#94A3B8",
    "purple": "#A78BFA",
    "grid": "#1B263B",
}

ANGEL_REFERENCE_DESIGNS = (
    ("Early glass screen", 0.08, 30.0e-3, 100.0),
    ("Baseline refractive flyer", 0.10, 5.6e-3, 27.0),
    ("Ultra-light flyer", 0.032, 2.5e-3, 11.0),
    ("Reflective foil", 1.00, 40.0e-3, 270.0),
)


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg_fig"],
        "axes.facecolor": PALETTE["bg_ax"],
        "axes.edgecolor": PALETTE["edge"],
        "axes.labelcolor": PALETTE["text"],
        "axes.titlecolor": PALETTE["text"],
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["text"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#0B1120",
        "legend.edgecolor": PALETTE["edge"],
        "legend.labelcolor": PALETTE["text"],
        "legend.fontsize": 8.8,
        "savefig.dpi": 200,
    })


def compute_study_results(f_target: float = 0.018) -> tuple[dict, dict]:
    """Run all 4 physics modules and return (json_summary, plot_payload)."""
    sys_em = cr3bp.DEFAULT
    mu = sys_em.mu

    # ---- Phase 1: CR3BP & SRP Dynamics -------------------------------------------------
    d_l1_m = cr3bp.l1_distance_from_secondary(sys_em, 0.0)
    efold_l1_days = cr3bp.e_folding_time_days(sys_em, 0.0)
    betas = np.linspace(0.0, 0.12, 80)
    d_srp_gm = np.array([cr3bp.l1_distance_from_secondary(sys_em, b) / 1e9 for b in betas])
    efold_srp_days = np.array([cr3bp.e_folding_time_days(sys_em, b) for b in betas])

    beta_base = cr3bp.lightness_number(5.6e-3, 0.10)
    d_base_m = cr3bp.l1_distance_from_secondary(sys_em, beta_base)

    amps_km = np.array([0.8e5, 1.6e5, 2.6e5])
    amps_nd = (amps_km * 1e3) / sys_em.length
    lyap_classical = cr3bp.lyapunov_family(amps_nd, mu, beta=0.0)
    lyap_srp = cr3bp.lyapunov_orbit(amps_nd[1], mu, beta=beta_base)

    sk_quiet = sk.simulate_impulsive(sys_em, beta=beta_base, interval_days=14.0, beta_noise=0.0, n_trials=200, seed=42)
    sk_noisy = sk.simulate_impulsive(sys_em, beta=beta_base, interval_days=14.0, beta_noise=0.01, n_trials=200, seed=42)

    # ---- Phase 2: Finite-Disk Limb-Darkened Shadow Optics ------------------------------
    d_opt_gm = np.linspace(1.2, 4.0, 60)
    eps_on_axis = np.array([shadow.efficiency(d * 1e9, 0.0) for d in d_opt_gm])
    eps_monthly = np.array([shadow.monthly_mean_efficiency(d * 1e9, 0.0) for d in d_opt_gm])

    area_l1_m2 = shadow.required_area(f_target, 1.5e9)
    radius_l1_m = float(np.sqrt(area_l1_m2 / np.pi))
    p_earth_km = np.linspace(0.0, 1.35 * k.R_EARTH, 120) / 1e3
    dim_profile = shadow.dimming_profile(p_earth_km * 1e3, 1.5e9, radius_l1_m)
    penumbra_edge_km = shadow.penumbra_radius_at_earth(1.5e9, radius_l1_m) / 1e3

    # ---- Phase 3: Climate Response (0-D & 1-D EBM) -------------------------------------
    ebm_model = ebm.calibrated_model()
    f_cancel_2x = ebm_model.blocked_fraction_to_cancel(2 * ebm.CO2_PREINDUSTRIAL, ebm.CO2_PREINDUSTRIAL)
    scen_runs = scenarios.run_scenarios(ebm_model)
    max_rates = {name: scenarios.max_warming_rate(res) for name, res in scen_runs.items()}

    lat_model = latitude.calibrated_latitude_model()
    t_lat_base = lat_model.solve()
    co2_2x = 2.0 * lat_model.co2_ref
    t_lat_warm = lat_model.solve(0.0, co2_2x)
    f_lat_restore = lat_model.shade_fraction_restoring_global_mean(co2_2x)
    t_lat_shaded = lat_model.solve(f_lat_restore, co2_2x)
    lat_resid = t_lat_shaded - t_lat_base

    # ---- Phase 4: Coupled Mass, Launch & Sensitivity Budget ----------------------------
    design_rows = []
    for label, q_val, sigma_val, angel_mt in ANGEL_REFERENCE_DESIGNS:
        des = budget.design(f_target, sigma_val, q_val)
        starship_self = budget.launches_required(des.mass, budget.LAUNCH_VEHICLES[2], transfer="self")
        starship_chem = budget.launches_required(des.mass, budget.LAUNCH_VEHICLES[2], transfer="chemical")
        design_rows.append({
            "name": label,
            "q": q_val,
            "sigma_g_m2": round(sigma_val * 1e3, 2),
            "beta": round(des.beta, 5),
            "distance_gm": round(des.distance / 1e9, 3),
            "efficiency": round(des.efficiency, 4),
            "area_million_km2": round(des.area / 1e12, 3),
            "mass_mt": round(des.mass / 1e9, 2),
            "angel_2006_mt": angel_mt,
            "starship_launches_self": int(round(starship_self)),
            "starship_launches_chemical": int(round(starship_chem)),
        })

    sigma_grid_g = np.geomspace(2.0, 80.0, 32)
    trade_curves = {}
    for q_val in (0.032, 0.10, 0.50, 1.00):
        masses_mt = []
        valid_sigmas = []
        for sg in sigma_grid_g:
            beta_try = cr3bp.lightness_number(sg * 1e-3, q_val)
            if beta_try >= 0.25:
                continue
            des = budget.design(f_target, sg * 1e-3, q_val)
            valid_sigmas.append(sg)
            masses_mt.append(des.mass / 1e9)
        trade_curves[q_val] = (np.array(valid_sigmas), np.array(masses_mt))

    sens = budget.sensitivity()
    sens_summary = {
        param: {
            "elasticity": round(vals[0], 4),
            "mass_low_mt": round(vals[1] / 1e9, 3),
            "mass_high_mt": round(vals[2] / 1e9, 3),
        }
        for param, vals in sens.items()
    }

    summary = {
        "target_insolation_reduction": f_target,
        "phase1_dynamics": {
            "classical_l1_distance_km": round(d_l1_m / 1e3, 1),
            "classical_l1_efolding_days": round(efold_l1_days, 2),
            "baseline_beta": round(beta_base, 5),
            "baseline_equilibrium_gm": round(d_base_m / 1e9, 3),
            "lyapunov_classical_period_days": round(lyap_classical[1].period * sys_em.time / k.DAY, 2),
            "lyapunov_srp_period_days": round(lyap_srp.period * sys_em.time / k.DAY, 2),
            "stationkeeping_quiet_dv_m_s_yr": round(sk_quiet.dv_per_year, 4),
            "stationkeeping_1pct_beta_noise_dv_m_s_yr": round(sk_noisy.dv_per_year, 2),
        },
        "phase2_optics": {
            "monthly_efficiency_at_1p5_gm": round(shadow.monthly_mean_efficiency(1.5e9), 4),
            "monthly_efficiency_at_3p0_gm": round(shadow.monthly_mean_efficiency(3.0e9), 4),
            "required_area_1p5_gm_million_km2": round(area_l1_m2 / 1e12, 3),
            "solid_disk_radius_km": round(radius_l1_m / 1e3, 1),
            "penumbra_radius_at_earth_km": round(penumbra_edge_km, 1),
            "peak_dimming_percent": round(float(dim_profile.max() * 100.0), 3),
        },
        "phase3_climate": {
            "ebm_calibrated_emissivity": round(ebm_model.emissivity, 4),
            "planck_climate_sensitivity_k": round(ebm_model.climate_sensitivity(), 3),
            "shade_fraction_to_cancel_2xco2": round(f_cancel_2x, 5),
            "max_warming_rate_k_per_decade": {name: round(val, 4) for name, val in max_rates.items()},
            "latitude_shade_fraction_2xco2": round(f_lat_restore, 5),
            "latitude_pole_residual_k": round(float(lat_resid[-1]), 3),
            "latitude_equator_residual_k": round(float(lat_resid[lat_model.n // 2]), 3),
        },
        "phase4_engineering": {
            "designs": design_rows,
            "sensitivity": sens_summary,
        },
    }

    payload = {
        "sys_em": sys_em,
        "betas": betas,
        "d_srp_gm": d_srp_gm,
        "efold_srp_days": efold_srp_days,
        "beta_base": beta_base,
        "d_base_gm": d_base_m / 1e9,
        "lyap_classical": lyap_classical,
        "lyap_srp": lyap_srp,
        "amps_km": amps_km,
        "d_opt_gm": d_opt_gm,
        "eps_on_axis": eps_on_axis,
        "eps_monthly": eps_monthly,
        "p_earth_km": p_earth_km,
        "dim_profile": dim_profile,
        "penumbra_edge_km": penumbra_edge_km,
        "scen_runs": scen_runs,
        "max_rates": max_rates,
        "lat_deg": lat_model.latitude_deg,
        "t_lat_base": t_lat_base,
        "t_lat_warm": t_lat_warm,
        "t_lat_shaded": t_lat_shaded,
        "lat_resid": lat_resid,
        "trade_curves": trade_curves,
        "design_rows": design_rows,
        "sens": sens,
    }
    return summary, payload


def render_figures(payload: dict, figures_dir: Path) -> list[Path]:
    """Render all 4 two-panel publication figures and return their file paths."""
    _configure_matplotlib()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    sys_em: cr3bp.System = payload["sys_em"]

    # ---- Figure 1: CR3BP SRP Equilibrium & Planar Lyapunov Orbits ----------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.plot(payload["betas"], payload["d_srp_gm"], color=PALETTE["navy"], lw=2.3, label="Equilibrium distance $d(\\beta)$")
    ax1.scatter([0.0, payload["beta_base"]], [payload["d_srp_gm"][0], payload["d_base_gm"]],
                color=[PALETTE["teal"], PALETTE["crimson"]], s=55, zorder=5)
    ax1.annotate("Classical $L_1$\n(1.50 Gm)", xy=(0.0, payload["d_srp_gm"][0]),
                 xytext=(0.015, 1.35), fontsize=8.5, arrowprops=dict(arrowstyle="->", color=PALETTE["teal"]))
    ax1.annotate(f"Baseline flyer\n($\\beta$={payload['beta_base']:.3f}, {payload['d_base_gm']:.2f} Gm)",
                 xy=(payload["beta_base"], payload["d_base_gm"]),
                 xytext=(0.043, 2.05), fontsize=8.5, arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"]))
    ax1.set_xlabel("Lightness number $\\beta = F_{\\mathrm{rad}} / F_{\\mathrm{grav}}$")
    ax1.set_ylabel("Distance sunward of Earth [Gm]", color=PALETTE["navy"])
    ax1.set_title("SRP-Displaced Sun–Earth $L_1$ Equilibrium")
    ax1_r = ax1.twinx()
    ax1_r.plot(payload["betas"], payload["efold_srp_days"], color=PALETTE["amber"], lw=1.8, ls="--", label="e-folding time")
    ax1_r.set_ylabel("Unstable e-folding time [days]", color=PALETTE["amber"])
    ax1_r.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    x_l1 = cr3bp.l1_position(sys_em.mu, 0.0)
    colors_lyap = ["#94A3B8", PALETTE["navy"], PALETTE["teal"]]
    for orb, amp_km, col in zip(payload["lyap_classical"], payload["amps_km"], colors_lyap):
        _, y = orb.sample(300)
        dx_km = (y[0] - x_l1) * sys_em.length / 1e6
        dy_km = y[1] * sys_em.length / 1e6
        ax2.plot(dx_km, dy_km, color=col, lw=1.8, label=f"$L_1$ Lyapunov ($A_x$={amp_km/1e3:.0f}k km)")
    _, y_srp = payload["lyap_srp"].sample(300)
    x_eq_srp = cr3bp.l1_position(sys_em.mu, payload["beta_base"])
    ax2.plot((y_srp[0] - x_eq_srp) * sys_em.length / 1e6, y_srp[1] * sys_em.length / 1e6,
             color=PALETTE["crimson"], lw=2.0, ls="--", label=f"SRP Lyapunov ($\\beta$={payload['beta_base']:.3f})")
    ax2.scatter([0.0], [0.0], color=PALETTE["text"], marker="+", s=70, zorder=6, label="Equilibrium point")
    ax2.set_xlabel("$x - x_{\\mathrm{eq}}$ [thousand km, + toward Earth]")
    ax2.set_ylabel("$y$ [thousand km]")
    ax2.set_title("Planar Lyapunov Orbits (Differential Correction)")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    p1 = figures_dir / "01_cr3bp_srp_lyapunov.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ---- Figure 2: Limb-Darkened Shadow Optics & Dimming Profile -----------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.plot(payload["d_opt_gm"], payload["eps_on_axis"], color=PALETTE["teal"], lw=2.0, ls="--", label="On-axis point element")
    ax1.plot(payload["d_opt_gm"], payload["eps_monthly"], color=PALETTE["navy"], lw=2.4, label="Monthly mean (Earth–Moon wobble)")
    ax1.scatter([1.5, 3.0], [0.68, 0.25], color=PALETTE["crimson"], s=65, zorder=6, label="Angel (2006) reference")
    ax1.set_xlabel("Shade distance sunward of Earth $d$ [Gm]")
    ax1.set_ylabel("Blocking efficiency $\\varepsilon = f \\pi R_E^2 / A$")
    ax1.set_title("Finite-Disk Blocking Efficiency vs. Distance")
    ax1.set_ylim(0.0, 1.05)
    ax1.legend(loc="upper right")

    ax2.plot(payload["p_earth_km"], payload["dim_profile"] * 100.0, color=PALETTE["navy"], lw=2.4,
             label="Disk shade at $L_1$ ($f = 1.8\\%$)")
    ax2.axvline(k.R_EARTH / 1e3, color=PALETTE["teal"], lw=1.6, ls="--", label=f"Earth limb ($R_E$ = {k.R_EARTH/1e3:.0f} km)")
    ax2.axvline(payload["penumbra_edge_km"], color=PALETTE["amber"], lw=1.6, ls=":",
                label=f"Penumbra edge ({payload['penumbra_edge_km']:.0f} km)")
    ax2.fill_between(payload["p_earth_km"], 0.0, payload["dim_profile"] * 100.0,
                     where=payload["p_earth_km"] <= k.R_EARTH / 1e3, color=PALETTE["navy"], alpha=0.14)
    ax2.set_xlabel("Transverse distance from shadow axis $p$ [km]")
    ax2.set_ylabel("Local solar dimming [%]")
    ax2.set_title("Penumbra Dimming Profile Across Earth's Disk")
    ax2.set_ylim(0.0, max(3.0, float(payload["dim_profile"].max() * 125.0)))
    ax2.legend(loc="upper right")

    fig.tight_layout()
    p2 = figures_dir / "02_penumbra_optics.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ---- Figure 3: 0-D EBM Scenarios & 1-D Latitude Residual ---------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    scen_styles = {
        "a) no shade": (PALETTE["crimson"], "-", 2.2),
        "b) full shade switched on": (PALETTE["teal"], "--", 1.9),
        "c) shade deployed over 20 yr": (PALETTE["navy"], "-", 2.2),
        "d) shade fails (termination shock)": (PALETTE["amber"], "-", 2.4),
    }
    for name, res in payload["scen_runs"].items():
        col, ls, lw = scen_styles[name]
        ax1.plot(res.t, res.temp - 273.15, color=col, ls=ls, lw=lw, label=name)
    ax1.axvline(100.0, color="#94A3B8", ls=":", lw=1.2)
    rate_shock = payload["max_rates"]["d) shade fails (termination shock)"]
    rate_noshade = payload["max_rates"]["a) no shade"]
    ax1.annotate(f"Termination shock:\n{rate_shock:.2f} K/decade\n({rate_shock/rate_noshade:.1f}x baseline)",
                 xy=(102.0, float(payload["scen_runs"]["d) shade fails (termination shock)"].temp[1030] - 273.15)),
                 xytext=(106.0, 14.25), fontsize=8.4,
                 arrowprops=dict(arrowstyle="->", color=PALETTE["amber"]))
    ax1.set_xlabel("Simulation time [years]")
    ax1.set_ylabel("Global mean surface temperature [°C]")
    ax1.set_title("0-D Energy Balance Model: Shade & Termination Shock")
    ax1.set_ylim(13.78, 15.42)
    ax1.legend(loc="lower left", fontsize=8.2)

    ax2.axhline(0.0, color="#64748B", lw=1.0)
    ax2.plot(payload["lat_deg"], payload["t_lat_warm"] - payload["t_lat_base"],
             color=PALETTE["crimson"], lw=1.9, ls="--", label="$2\\times\\mathrm{CO}_2$, no shade")
    ax2.plot(payload["lat_deg"], payload["lat_resid"], color=PALETTE["navy"], lw=2.5,
             label="$2\\times\\mathrm{CO}_2$ + shade (global mean restored)")
    ax2.fill_between(payload["lat_deg"], 0.0, payload["lat_resid"],
                     where=payload["lat_resid"] >= 0, color=PALETTE["crimson"], alpha=0.16, label="Polar residual warming")
    ax2.fill_between(payload["lat_deg"], 0.0, payload["lat_resid"],
                     where=payload["lat_resid"] < 0, color=PALETTE["teal"], alpha=0.16, label="Tropical over-cooling")
    ax2.set_xlabel("Latitude [deg]")
    ax2.set_ylabel("Temperature anomaly $\\Delta T$ [K]")
    ax2.set_title("1-D Budyko–Sellers Model: Residual Latitude Pattern")
    ax2.set_xlim(-90, 90)
    ax2.legend(loc="center", bbox_to_anchor=(0.5, 0.54), fontsize=8.2)

    fig.tight_layout()
    p3 = figures_dir / "03_climate_response.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # ---- Figure 4: Mass Trade-off & Sensitivity Elasticity -----------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    q_colors = {0.032: PALETTE["teal"], 0.10: PALETTE["navy"], 0.50: PALETTE["amber"], 1.00: PALETTE["crimson"]}
    for q_val, (sigmas, masses) in payload["trade_curves"].items():
        ax1.plot(sigmas, masses, color=q_colors[q_val], lw=2.2, label=f"$Q = {q_val:g}$")
    for row in payload["design_rows"]:
        ax1.scatter([row["sigma_g_m2"]], [row["mass_mt"]], color="#FFFFFF", edgecolor=PALETTE["bg_fig"], lw=1.0, s=55, zorder=6)
    ax1.annotate("Baseline\n(27 Mt)", xy=(5.6, 27.0), xytext=(8.5, 16.0), fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color="#FFFFFF"))
    ax1.annotate("Reflective foil\n(270 Mt)", xy=(40.0, 270.0), xytext=(12.0, 340.0), fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color="#FFFFFF"))
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([2, 5, 10, 20, 40, 80])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Shade areal density $\\sigma$ [g/m$^2$]")
    ax1.set_ylabel("Total shade mass $M$ [million tonnes]")
    ax1.set_title("Coupled SRP–Optics Mass Trade-Off ($f = 1.8\\%$)")
    ax1.legend(title="SRP efficiency $Q$", loc="lower right")

    sens = payload["sens"]
    labels_map = {
        "f": "Insolation target $f$",
        "sigma": "Areal density $\\sigma$",
        "q": "SRP efficiency $Q$",
        "u": "Limb darkening $u$",
        "wobble": "Earth–Moon wobble",
    }
    ordered = sorted(sens.items(), key=lambda kv: abs(kv[1][0]))
    names = [labels_map.get(k_name, k_name) for k_name, _ in ordered]
    elasts = [vals[0] for _, vals in ordered]
    bar_colors = [PALETTE["navy"] if e >= 0 else PALETTE["teal"] for e in elasts]
    y_pos = np.arange(len(names))
    bars = ax2.barh(y_pos, elasts, color=bar_colors, height=0.58)
    ax2.axvline(0.0, color="#475569", lw=1.0)
    for bar, val in zip(bars, elasts):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}",
                 va="center", ha=ha, fontsize=9, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.set_xlim(min(elasts) - 0.25, max(elasts) + 0.25)
    ax2.set_xlabel("Logarithmic elasticity $\\partial \\ln M / \\partial \\ln p$")
    ax2.set_title("One-at-a-Time Mass Sensitivity (Baseline Design)")

    fig.tight_layout()
    p4 = figures_dir / "04_mass_sensitivity_budget.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the end-to-end L1 sunshade physics study.")
    parser.add_argument("--f-target", type=float, default=0.018, help="Target insolation reduction fraction (default: 0.018)")
    parser.add_argument("--results-path", type=Path, default=ROOT / "results" / "study_summary.json",
                        help="Path to write JSON summary output")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures",
                        help="Directory to write publication PNG figures")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure rendering and only write JSON summary")
    parser.add_argument("--animations", action="store_true", help="Also generate animated GIF figures")
    args = parser.parse_args(argv)

    summary, payload = compute_study_results(f_target=args.f_target)
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    args.results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    saved_figs: list[Path] = []
    if not args.no_plots:
        saved_figs = render_figures(payload, args.figures_dir)
    if args.animations:
        from scripts.generate_animations import generate_all_animations
        saved_figs.extend(generate_all_animations(args.figures_dir))

    print(f"Wrote study summary: {args.results_path}")
    for p in saved_figs:
        print(f"Rendered figure:     {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
