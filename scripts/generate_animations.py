"""Generate physics-driven animated GIFs for the L1 Sunshade Study.

Produces three publication-grade, loopable dark-observatory animations computed
directly from the physical models in `src/`:
  1. `anim_01_orbital_mechanics.gif`        — CR3BP SRP-displaced Lyapunov orbit & instability
  2. `anim_02_penumbra_eclipse.gif`         — Monthly lunar-wobble 2-D penumbra dimming across Earth
  3. `anim_03_climate_termination_shock.gif`— 150-yr 0-D EBM + live 1-D Budyko–Sellers thermal globe

Usage:
    python scripts/generate_animations.py
    python scripts/generate_animations.py --figures-dir figures
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import constants as k
from src.climate import ebm, latitude, scenarios
from src.dynamics import cr3bp, stationkeeping as sk
from src.optics import shadow

# Cohesive dark-observatory aerospace palette
BG_FIG = "#070B14"
BG_AX = "#0D1322"
EDGE = "#26334D"
GRID = "#1B263B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GOLD = "#FBBF24"
CYAN = "#38BDF8"
CORAL = "#FB7185"
EMERALD = "#34D399"
VIOLET = "#A78BFA"
AMBER = "#F59E0B"


def _apply_dark_theme() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_AX,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "legend.facecolor": "#0B1120",
        "legend.edgecolor": EDGE,
        "legend.labelcolor": TEXT,
        "legend.fontsize": 8.4,
    })


def _capture_frame(fig: plt.Figure, dpi: int = 100) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=BG_FIG)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.load()
    return img


def _save_gif(frames: list[Image.Image], path: Path, fps: int = 15, hold_last: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000 / fps))
    durations = [duration_ms] * len(frames)
    if hold_last > 0 and durations:
        durations[-1] = duration_ms * (1 + hold_last)

    # Quantize with a shared global palette computed from a representative contact strip
    sample_idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for i, idx in enumerate(sample_idx):
        strip.paste(frames[idx], (0, i * h))
    palette_img = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    quantized = [f.quantize(palette=palette_img, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return path


# --------------------------------------------------------------------------------------
# Animation 1: Orbital Mechanics — SRP-Displaced L1 Lyapunov Orbit & Instability
# --------------------------------------------------------------------------------------
def build_orbital_animation(figures_dir: Path, n_frames: int = 72) -> Path:
    _apply_dark_theme()
    sys_em = cr3bp.DEFAULT
    mu = sys_em.mu
    beta_base = cr3bp.lightness_number(5.6e-3, 0.10)
    d_l1_gm = cr3bp.l1_distance_from_secondary(sys_em, 0.0) / 1e9
    d_srp_gm = cr3bp.l1_distance_from_secondary(sys_em, beta_base) / 1e9
    efold_days = cr3bp.e_folding_time_days(sys_em, 0.0)

    # True CR3BP Lyapunov orbit around SRP-displaced equilibrium
    amp_nd = 2.0e8 / sys_em.length
    orb_srp = cr3bp.lyapunov_orbit(amp_nd, mu, beta=beta_base)
    orb_l1 = cr3bp.lyapunov_orbit(amp_nd, mu, beta=0.0)
    period_days = orb_srp.period * sys_em.time / k.DAY
    _, y_srp = orb_srp.sample(n_frames + 1)
    _, y_l1 = orb_l1.sample(n_frames + 1)
    x_eq_srp = cr3bp.l1_position(mu, beta_base)
    x_eq_l1 = cr3bp.l1_position(mu, 0.0)

    # Relative orbit coords in 10^5 km (100k km)
    srp_dx = (y_srp[0, :-1] - x_eq_srp) * sys_em.length / 1e8
    srp_dy = y_srp[1, :-1] * sys_em.length / 1e8
    l1_dx = (y_l1[0, :-1] - x_eq_l1) * sys_em.length / 1e8
    l1_dy = y_l1[1, :-1] * sys_em.length / 1e8

    # True DOP853 divergence from 1 km nudge
    t_div, sep_m, _ = cr3bp.divergence_from_equilibrium(1e3, sys_em, beta=0.0, days=210.0, n=600)
    sep_km = sep_m / 1e3
    sk_res = sk.simulate_impulsive(sys_em, beta=0.0, interval_days=14.0, n_trials=60, seed=7)
    sk_bound_km = sk_res.max_excursion / 1e3

    # Pre-seeded subtle starfield for the left schematic
    rng = np.random.default_rng(42)
    star_x = rng.uniform(-0.8, 10.6, 85)
    star_y = rng.uniform(-3.9, 3.9, 85)
    star_s = rng.uniform(2, 11, 85)
    star_a = rng.uniform(0.15, 0.55, 85)

    frames: list[Image.Image] = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.13, wspace=0.25)

    fig.suptitle("Sun–Earth L1 Space Sunshade: SRP Orbit & Saddle Instability",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.955)
    fig.text(0.5, 0.898,
             "Solar radiation pressure pushes the balance point 625,000 km sunward of classical L1 — and L1 drift doubles every ~16 days",
             ha="center", fontsize=9.2, color=MUTED)

    # Schematic horizontal positions (not to scale — cleanly proportioned)
    sun_x = 0.45
    srp_x = 3.75
    l1_x = 6.55
    earth_x = 9.45
    orbit_scale_x = 0.24
    orbit_scale_y = 0.34

    # Precompute static panel-2 lines
    ax2.set_yscale("log")
    ax2.set_xlim(0, 215)
    ax2.set_ylim(0.5, 2.5e4)
    ax2.set_xlabel("Time after 1 km nudge [days]")
    ax2.set_ylabel("Distance from L1 equilibrium [km]")
    ax2.set_title("Why Active Station Keeping Is Mandatory")
    ax2.plot(t_div, sep_km, color=CORAL, alpha=0.22, lw=1.4)
    ax2.axhline(sk_bound_km, color=EMERALD, lw=1.8, ls="--",
                label=f"14-day station keeping (< {sk_bound_km:.0f} km, {sk_res.dv_per_year:.2f} m/s/yr)")
    div_line, = ax2.plot([], [], color=CORAL, lw=2.5, label=f"Uncontrolled drift (e-folds every {efold_days:.1f} d)")
    div_dot, = ax2.plot([], [], "o", color="#FFF1F2", markeredgecolor=CORAL, markeredgewidth=2.2, ms=7.5, zorder=8)
    div_badge = ax2.text(
        0.04, 0.82, "", transform=ax2.transAxes, fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#131B2E", edgecolor=CORAL, lw=1.1),
        color=TEXT,
    )
    ax2.legend(loc="lower right")

    for i in range(n_frames):
        ax1.clear()
        ax1.set_facecolor("#050811")
        ax1.grid(False)
        ax1.set_xlim(-0.4, 10.5)
        ax1.set_ylim(-3.6, 3.6)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title("Rotating Frame Schematic (True CR3BP Lyapunov Orbits)")

        # Starfield
        ax1.scatter(star_x, star_y, s=star_s, color="#CBD5E1", alpha=star_a, linewidths=0)

        # Sun–Earth axis
        ax1.axhline(0.0, color="#334155", lw=0.9, ls=":")

        # Glowing Sun on left
        for r_glow, a_glow in [(1.55, 0.07), (1.20, 0.14), (0.92, 0.25)]:
            ax1.add_patch(mpatches.Circle((sun_x, 0.0), r_glow, color=GOLD, alpha=a_glow, lw=0))
        ax1.add_patch(mpatches.Circle((sun_x, 0.0), 0.72, color="#FDE047", ec=GOLD, lw=1.5, zorder=4))
        ax1.text(sun_x, -1.25, "SUN", ha="center", va="top", fontsize=9, fontweight="bold", color=GOLD)

        # Current shade position on SRP Lyapunov orbit
        sx = srp_x + srp_dx[i] * orbit_scale_x
        sy = srp_dy[i] * orbit_scale_y

        # Earth with subtle lunar wobble
        phase = 2.0 * np.pi * i / n_frames
        ey = 0.22 * np.sin(3.0 * phase)

        # Translucent penumbra shadow cone from shade to Earth
        cone = mpatches.Polygon(
            [[sx, sy + 0.16], [earth_x + 0.12, ey + 0.78], [earth_x + 0.12, ey - 0.78], [sx, sy - 0.16]],
            closed=True, facecolor=CYAN, alpha=0.09, edgecolor="none", zorder=2,
        )
        ax1.add_patch(cone)
        ax1.plot([sx, earth_x], [sy + 0.16, ey + 0.72], color=CYAN, alpha=0.22, lw=0.8, ls="--")
        ax1.plot([sx, earth_x], [sy - 0.16, ey - 0.72], color=CYAN, alpha=0.22, lw=0.8, ls="--")

        # Classical L1 orbit & marker
        ax1.plot(l1_x + l1_dx * orbit_scale_x, l1_dy * orbit_scale_y,
                 color=MUTED, lw=1.1, ls=":", alpha=0.55)
        ax1.scatter([l1_x], [0.0], color=MUTED, marker="+", s=60, zorder=5)
        ax1.text(l1_x, -2.35, f"Classical L1\n({d_l1_gm:.2f} Gm)", ha="center", va="top", fontsize=8.0, color=MUTED)

        # SRP-displaced Lyapunov orbit & glowing trail
        ax1.plot(srp_x + srp_dx * orbit_scale_x, srp_dy * orbit_scale_y,
                 color=CORAL, lw=1.2, alpha=0.32, zorder=3)
        trail_len = 22
        idx_trail = [(i - k_step) % n_frames for k_step in range(trail_len, -1, -1)]
        tx = srp_x + srp_dx[idx_trail] * orbit_scale_x
        ty = srp_dy[idx_trail] * orbit_scale_y
        for seg in range(len(tx) - 1):
            frac = (seg + 1) / len(tx)
            ax1.plot(tx[seg:seg + 2], ty[seg:seg + 2], color=CORAL, alpha=0.85 * frac**1.5, lw=2.4, zorder=4)

        ax1.scatter([srp_x], [0.0], color=CORAL, marker="+", s=65, zorder=5)
        ax1.text(srp_x, -2.35, f"SRP Equilibrium\n({d_srp_gm:.2f} Gm, β={beta_base:.3f})",
                 ha="center", va="top", fontsize=8.2, fontweight="bold", color=CORAL)

        # Solar radiation pressure arrow pushing sunward-equilibrated shade
        ax1.annotate("", xy=(sx - 0.85, sy), xytext=(sx - 0.12, sy),
                     arrowprops=dict(arrowstyle="<-", color=GOLD, lw=1.8))
        ax1.text(sx - 0.50, sy + 0.28, "SRP", ha="center", fontsize=7.6, color=GOLD, fontweight="bold")

        # Sunshade spacecraft marker
        ax1.plot([sx, sx], [sy - 0.24, sy + 0.24], color="#F8FAFC", lw=3.6, solid_capstyle="round", zorder=7)
        ax1.scatter([sx], [sy], color=CORAL, ec="#FFFFFF", lw=1.2, s=55, zorder=8)

        # Earth + subtle atmosphere halo
        ax1.add_patch(mpatches.Circle((earth_x, ey), 0.58, color=CYAN, alpha=0.14, lw=0, zorder=4))
        ax1.add_patch(mpatches.Circle((earth_x, ey), 0.42, color="#0284C7", ec=CYAN, lw=1.6, zorder=5))
        ax1.text(earth_x, ey - 0.85, "EARTH\n(±4,671 km wobble)", ha="center", va="top", fontsize=8.0, color=CYAN)

        # HUD telemetry box
        day_now = period_days * (i / n_frames)
        ax1.text(
            0.03, 0.94,
            f"SRP Lyapunov Day {day_now:5.1f} / {period_days:.0f} d   |   Not to scale",
            transform=ax1.transAxes, va="top", fontsize=8.3, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0B1120", edgecolor=EDGE, alpha=0.92),
        )

        # Update right panel divergence trace
        k_div = max(2, int(round((i + 1) / n_frames * len(t_div))))
        div_line.set_data(t_div[:k_div], sep_km[:k_div])
        div_dot.set_data([t_div[k_div - 1]], [sep_km[k_div - 1]])
        cur_day = t_div[k_div - 1]
        cur_sep = sep_km[k_div - 1]
        div_badge.set_text(f"Day {cur_day:5.1f}\nDrift: {cur_sep:,.0f} km")

        frames.append(_capture_frame(fig, dpi=100))

    plt.close(fig)
    out_path = figures_dir / "anim_01_orbital_mechanics.gif"
    return _save_gif(frames, out_path, fps=15, hold_last=10)


# --------------------------------------------------------------------------------------
# Animation 2: Limb-Darkened Penumbra Sweeping Across Earth Over a Lunar Month
# --------------------------------------------------------------------------------------
def build_penumbra_animation(figures_dir: Path, n_frames: int = 64) -> Path:
    _apply_dark_theme()
    d_l1 = 1.5e9
    f_target = 0.018
    area_m2 = shadow.required_area(f_target, d_l1)
    shade_r = float(np.sqrt(area_m2 / np.pi))
    pen_r_km = shadow.penumbra_radius_at_earth(d_l1, shade_r) / 1e3
    re_km = k.R_EARTH / 1e3
    wobble_km = k.EARTH_BARYCENTRE_OFFSET / 1e3

    # Exact radial dimming profile computed once from the limb-darkened integral
    r_max_km = re_km + pen_r_km + wobble_km + 500.0
    r_grid_km = np.linspace(0.0, r_max_km, 220)
    dim_grid_pct = shadow.dimming_profile(r_grid_km * 1e3, d_l1, shade_r) * 100.0
    peak_dim = float(dim_grid_pct.max())

    # 2-D grid over Earth's sunlit plane
    lim_km = 1.48 * re_km
    gx = np.linspace(-lim_km, lim_km, 170)
    gy = np.linspace(-lim_km, lim_km, 170)
    XX, YY = np.meshgrid(gx, gy)
    RR_earth = np.hypot(XX, YY)
    earth_mask = RR_earth <= re_km

    # Lunar month efficiency curve (exact `shadow.efficiency`)
    days_month = np.linspace(0.0, 29.53, n_frames, endpoint=False)
    phases = 2.0 * np.pi * days_month / 29.53
    offsets_km = wobble_km * np.sin(phases)
    eps_series = np.array([shadow.efficiency(d_l1, shade_r, earth_offset=off * 1e3) for off in offsets_km])
    eps_mean = float(np.mean(eps_series))

    # Custom high-contrast dimming colormap (0% = deep space / sunlit gold, 2.8% = cool deep shadow)
    cmap_shadow = mcolors.LinearSegmentedColormap.from_list(
        "sun_dim", ["#0B1324", "#1E3A5F", "#0284C7", "#38BDF8", "#FBBF24"], N=256
    )

    frames: list[Image.Image] = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.83, bottom=0.13, wspace=0.28)

    fig.suptitle("Why an L1 Sunshade Never Causes a Total Eclipse",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.955)
    fig.text(0.5, 0.898,
             "The Sun's 0.53° finite disk smears the shadow into an 8,091 km penumbra — max ~2.7% dimming as Earth wobbles around the Earth–Moon barycentre",
             ha="center", fontsize=9.0, color=MUTED)

    # Static heatmap artist initialized once, updated in-place
    im = ax1.imshow(
        np.zeros_like(XX),
        extent=[-lim_km, lim_km, -lim_km, lim_km],
        origin="lower",
        cmap=cmap_shadow,
        vmin=0.0,
        vmax=3.0,
        interpolation="bilinear",
    )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Local solar dimming [%]", color=TEXT, fontsize=8.8)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)

    earth_circle = mpatches.Circle((0.0, 0.0), re_km, fill=False, ec=CYAN, lw=2.3, zorder=6, label="Earth limb (6,371 km)")
    pen_circle = mpatches.Circle((0.0, 0.0), pen_r_km, fill=False, ec=GOLD, lw=1.6, ls="--", zorder=5, label="Penumbra edge (8,091 km)")
    ax1.add_patch(earth_circle)
    ax1.add_patch(pen_circle)
    shadow_center_dot, = ax1.plot([], [], "+", color=GOLD, ms=10, mew=2.0, zorder=7)
    ax1.set_xlim(-lim_km, lim_km)
    ax1.set_ylim(-lim_km, lim_km)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Transverse plane x [km, Earth-centred]")
    ax1.set_ylabel("y [km]")
    ax1.set_title("2-D Limb-Darkened Shadow on Earth's Disk")
    ax1.legend(loc="lower left", fontsize=7.9)
    hud_left = ax1.text(
        0.03, 0.96, "", transform=ax1.transAxes, va="top", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0B1120", edgecolor=EDGE, alpha=0.92),
    )

    # Right panel: live efficiency curve over 29.5-day synodic month
    days_plot = np.append(days_month, 29.53)
    eps_plot = np.append(eps_series, eps_series[0])
    ax2.plot(days_plot, eps_plot, color=CYAN, lw=2.2, label="Instantaneous efficiency $\\varepsilon(t)$")
    ax2.axhline(eps_mean, color=GOLD, lw=1.8, ls="--", label=f"Monthly mean $\\bar{{\\varepsilon}}$ = {eps_mean:.3f} (Angel 2006: 0.68)")
    ax2.fill_between(days_plot, eps_plot, eps_mean, where=eps_plot >= eps_mean, color=EMERALD, alpha=0.14)
    ax2.fill_between(days_plot, eps_plot, eps_mean, where=eps_plot < eps_mean, color=CORAL, alpha=0.14)
    eff_dot, = ax2.plot([], [], "o", color="#FFFFFF", markeredgecolor=CYAN, markeredgewidth=2.3, ms=8.5, zorder=8)
    eff_vline = ax2.axvline(0.0, color=GOLD, lw=1.1, ls=":", alpha=0.7)
    ax2.set_xlim(0.0, 29.53)
    ax2.set_ylim(0.44, 0.92)
    ax2.set_xlabel("Lunar synodic month [days]")
    ax2.set_ylabel("Blocking efficiency $\\varepsilon = f \\pi R_E^2 / A$")
    ax2.set_title("Monthly Efficiency Swing from Lunar Wobble")
    ax2.legend(loc="lower left", fontsize=8.3)
    hud_right = ax2.text(
        0.97, 0.95, "", transform=ax2.transAxes, va="top", ha="right", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#131B2E", edgecolor=CYAN, lw=1.1),
    )

    for i in range(n_frames):
        off = offsets_km[i]
        # Shade sits on Sun-barycentre axis; in Earth-centred coordinates shadow centre is at (-off, 0)
        sx_c = -off
        r_shadow = np.hypot(XX - sx_c, YY)
        dim_2d = np.interp(r_shadow, r_grid_km, dim_grid_pct, right=0.0)
        # Dim outside Earth slightly so Earth's disk stands out clearly
        display_2d = np.where(earth_mask, dim_2d, dim_2d * 0.35)
        im.set_data(display_2d)
        pen_circle.center = (sx_c, 0.0)
        shadow_center_dot.set_data([sx_c], [0.0])

        earth_peak = float(np.max(dim_2d[earth_mask]))
        earth_mean = float(np.mean(dim_2d[earth_mask]))
        hud_left.set_text(f"Lunar Day {days_month[i]:4.1f}  |  Peak {earth_peak:.2f}%  |  Mean {earth_mean:.2f}%")

        eff_dot.set_data([days_month[i]], [eps_series[i]])
        eff_vline.set_xdata([days_month[i], days_month[i]])
        hud_right.set_text(
            f"Earth offset: {off:+6.0f} km\n"
            f"Efficiency ε: {eps_series[i]:.3f}\n"
            f"Peak shadow:  {peak_dim:.2f}% (no umbra)"
        )

        frames.append(_capture_frame(fig, dpi=100))

    plt.close(fig)
    out_path = figures_dir / "anim_02_penumbra_eclipse.gif"
    return _save_gif(frames, out_path, fps=15)


# --------------------------------------------------------------------------------------
# Animation 3: 150-Year Climate Trajectories & Live 1-D Budyko–Sellers Thermal Globe
# --------------------------------------------------------------------------------------
def build_climate_animation(figures_dir: Path, n_frames: int = 84) -> Path:
    _apply_dark_theme()
    ebm_model = ebm.calibrated_model()
    scen_runs = scenarios.run_scenarios(ebm_model)
    max_rates = {name: scenarios.max_warming_rate(res) for name, res in scen_runs.items()}

    run_a = scen_runs["a) no shade"]
    run_b = scen_runs["b) full shade switched on"]
    run_c = scen_runs["c) shade deployed over 20 yr"]
    run_d = scen_runs["d) shade fails (termination shock)"]

    # 1-D Budyko–Sellers latitude model evaluated dynamically along Scenario (d)
    # Reference baseline: Pre-Industrial (280 ppm), so shaded 560 ppm clearly reveals
    # tropical over-cooling (blue) vs. polar residual warming (red) at zero global mean!
    lat_model = latitude.calibrated_latitude_model()
    t_lat_pre = lat_model.solve(0.0, ebm.CO2_PREINDUSTRIAL)
    sin_lat = lat_model.x  # sin(latitude) in [-1, 1]

    # Sample frame indices across the 150-year run (0..1500)
    idx_frames = np.linspace(0, len(run_d.t) - 1, n_frames, dtype=int)

    # Precompute 1-D latitude temperature anomalies vs. Pre-Industrial (280 ppm),
    # aligned to the transient 0-D EBM global mean so ocean thermal lag is preserved.
    t_d_pre = ebm_model.equilibrium_temperature(0.0, ebm.CO2_PREINDUSTRIAL)
    lat_anomalies = []
    for idx in idx_frames:
        co2_now = float(run_d.co2[idx])
        f_now = float(run_d.f[idx])
        t_eq_lat = lat_model.solve(f_now, co2_now)
        eq_anom = t_eq_lat - t_lat_pre
        eq_mean = float(np.mean(eq_anom))
        trans_mean = float(run_d.temp[idx] - t_d_pre)
        lat_anomalies.append(eq_anom - eq_mean + trans_mean)
    lat_anomalies = np.array(lat_anomalies)

    # Precompute 2-D unit globe mesh for crisp latitude-band rendering
    g_res = 180
    gx = np.linspace(-1.12, 1.12, g_res)
    gy = np.linspace(-1.12, 1.12, g_res)
    GX, GY = np.meshgrid(gx, gy)
    GR = np.hypot(GX, GY)
    globe_mask = GR <= 1.0
    # Subtle 3-D spherical shading factor (brightest slightly upper-left)
    gz = np.sqrt(np.clip(1.0 - GX**2 - GY**2, 0.0, None))
    light = np.clip(0.58 + 0.42 * (0.35 * (-GX) + 0.35 * GY + 0.86 * gz), 0.38, 1.0)

    cmap_temp = mcolors.LinearSegmentedColormap.from_list(
        "climate_anom", ["#0369A1", "#38BDF8", "#E2E8F0", "#FBBF24", "#EF4444", "#991B1B"], N=256
    )
    norm_temp = mcolors.TwoSlopeNorm(vmin=-0.55, vcenter=0.0, vmax=1.25)

    frames: list[Image.Image] = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.90, top=0.82, bottom=0.13, wspace=0.20)

    fig.suptitle("150-Year Climate Response: Regional Mismatch & Termination Shock",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.955)
    phase_banner = fig.text(0.5, 0.895, "", ha="center", fontsize=9.6, fontweight="bold", color=CYAN)

    # Left panel setup
    ax1.set_xlim(0, 152)
    ax1.set_ylim(13.82, 15.44)
    ax1.set_xlabel("Simulation year")
    ax1.set_ylabel("Global mean surface temperature [°C]")
    ax1.set_title("0-D Energy Balance Model (4 Scenarios)")
    ax1.axvspan(30, 50, color=CYAN, alpha=0.06)
    ax1.axvline(100, color=CORAL, ls=":", lw=1.3, alpha=0.75)
    ax1.text(40, 15.34, "20-yr\ndeploy", ha="center", va="top", fontsize=7.8, color=CYAN, alpha=0.85)
    ax1.text(101.5, 13.88, "Year 100:\nShade fails", ha="left", va="bottom", fontsize=8.0, color=CORAL, fontweight="bold")

    # Faint full ghost curves so viewer immediately understands context
    ax1.plot(run_a.t, run_a.temp - 273.15, color=CORAL, alpha=0.18, lw=1.3)
    ax1.plot(run_b.t, run_b.temp - 273.15, color=EMERALD, alpha=0.16, lw=1.1, ls="--")
    ax1.plot(run_c.t, run_c.temp - 273.15, color=CYAN, alpha=0.18, lw=1.3)
    ax1.plot(run_d.t, run_d.temp - 273.15, color=GOLD, alpha=0.18, lw=1.4)

    line_a, = ax1.plot([], [], color=CORAL, lw=2.0, label="a) No shade")
    line_b, = ax1.plot([], [], color=EMERALD, lw=1.5, ls="--", label="b) Instant full shade")
    line_c, = ax1.plot([], [], color=CYAN, lw=2.0, label="c) 20-yr gradual ramp")
    line_d, = ax1.plot([], [], color=GOLD, lw=2.6, label="d) Shade fails (termination shock)")
    dot_d, = ax1.plot([], [], "o", color="#FFFFFF", markeredgecolor=GOLD, markeredgewidth=2.3, ms=8.0, zorder=9)
    shock_note = ax1.text(
        104, 14.48, "", fontsize=8.5, fontweight="bold", color=TEXT,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#2A0F18", edgecolor=CORAL, lw=1.2),
        visible=False,
    )
    ax1.legend(loc="lower left", fontsize=8.0)

    # Right panel: Thermal Globe
    ax2.set_facecolor("#050811")
    ax2.grid(False)
    ax2.set_xlim(-1.25, 1.25)
    ax2.set_ylim(-1.42, 1.24)
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("Live 1-D Latitude Anomaly (Scenario d)")

    globe_im = ax2.imshow(
        np.zeros((g_res, g_res, 4)),
        extent=[-1.12, 1.12, -1.12, 1.12],
        origin="lower",
        zorder=3,
    )
    # Latitude graticule arcs on globe
    for lat_line in (-60, -30, 0, 30, 60):
        y_l = np.sin(np.radians(lat_line))
        x_max = np.sqrt(max(0.0, 1.0 - y_l**2))
        ax2.plot([-x_max, x_max], [y_l, y_l], color="#0F172A", alpha=0.35, lw=0.8, zorder=4)
    ax2.add_patch(mpatches.Circle((0.0, 0.0), 1.0, fill=False, ec="#64748B", lw=1.6, zorder=5))
    ax2.text(0.0, 1.05, "North Pole (+90°)", ha="center", va="bottom", fontsize=8.0, color=MUTED)
    ax2.text(0.0, -1.04, "South Pole (−90°)", ha="center", va="top", fontsize=8.0, color=MUTED)
    ax2.text(1.04, 0.0, "0°", ha="left", va="center", fontsize=8.0, color=MUTED)

    sm = plt.cm.ScalarMappable(cmap=cmap_temp, norm=norm_temp)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.048, pad=0.04)
    cbar.set_label("ΔT vs. Pre-Industrial [K]", color=TEXT, fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)

    globe_hud = ax2.text(
        0.5, 0.025, "", transform=ax2.transAxes, ha="center", va="bottom", fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0B1120", edgecolor=EDGE, alpha=0.94),
        zorder=8,
    )

    rate_shock = max_rates["d) shade fails (termination shock)"]
    rate_base = max_rates["a) no shade"]

    for f_i, idx in enumerate(idx_frames):
        yr = float(run_d.t[idx])
        co2_now = float(run_d.co2[idx])
        f_pct = float(run_d.f[idx]) * 100.0

        line_a.set_data(run_a.t[:idx + 1], run_a.temp[:idx + 1] - 273.15)
        line_b.set_data(run_b.t[:idx + 1], run_b.temp[:idx + 1] - 273.15)
        line_c.set_data(run_c.t[:idx + 1], run_c.temp[:idx + 1] - 273.15)
        line_d.set_data(run_d.t[:idx + 1], run_d.temp[:idx + 1] - 273.15)
        dot_d.set_data([yr], [run_d.temp[idx] - 273.15])

        if yr < 30.0:
            phase_banner.set_text(f"Year {yr:5.1f}  •  Unshaded CO₂ Rise ({co2_now:.0f} ppm)  •  Shade: 0.00%")
            phase_banner.set_color(MUTED)
            shock_note.set_visible(False)
        elif yr < 50.0:
            phase_banner.set_text(f"Year {yr:5.1f}  •  Gradual Sunshade Deployment ({co2_now:.0f} ppm)  •  Shade: {f_pct:.2f}%")
            phase_banner.set_color(CYAN)
            shock_note.set_visible(False)
        elif yr < 100.0:
            phase_banner.set_text(f"Year {yr:5.1f}  •  Shaded Equilibrium ({co2_now:.0f} ppm, Shade {f_pct:.2f}%) — Tropics cool, poles stay warmer!")
            phase_banner.set_color(EMERALD)
            shock_note.set_visible(False)
        else:
            phase_banner.set_text(f"Year {yr:5.1f}  •  TERMINATION SHOCK — Shade lost at {co2_now:.0f} ppm CO₂!")
            phase_banner.set_color(CORAL)
            shock_note.set_text(f"Peak warming surge:\n{rate_shock:.2f} K/decade\n({rate_shock/rate_base:.1f}× baseline)")
            shock_note.set_visible(True)

        # Paint 1-D latitude anomaly onto 2-D shaded globe
        anom_lat = lat_anomalies[f_i]
        # Map pixel GY (which equals sin(latitude) on orthographic projection!) to anomaly
        anom_2d = np.interp(np.clip(GY, -1.0, 1.0), sin_lat, anom_lat)
        rgba = cmap_temp(norm_temp(anom_2d))
        rgba[..., :3] *= light[..., None]
        rgba[..., 3] = np.where(globe_mask, 1.0, 0.0)
        globe_im.set_data(rgba)

        pole_dt = float(anom_lat[-1])
        eq_dt = float(anom_lat[len(anom_lat) // 2])
        globe_hud.set_text(f"Poles: {pole_dt:+.2f} K   |   Equator: {eq_dt:+.2f} K")

        frames.append(_capture_frame(fig, dpi=100))

    plt.close(fig)
    out_path = figures_dir / "anim_03_climate_termination_shock.gif"
    return _save_gif(frames, out_path, fps=15, hold_last=16)


def generate_all_animations(figures_dir: Path = ROOT / "figures") -> list[Path]:
    return [
        build_orbital_animation(figures_dir),
        build_penumbra_animation(figures_dir),
        build_climate_animation(figures_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate physics animations for l1-sunshade-study.")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures", help="Output directory for GIFs")
    args = parser.parse_args(argv)

    paths = generate_all_animations(args.figures_dir)
    for p in paths:
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated animation: {p} ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
