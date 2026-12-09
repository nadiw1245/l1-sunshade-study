"""Interactive Mission Control for the Sun–Earth L1 Space Sunshade Study.

Launch locally:
    pip install -e ".[app]"
    streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import constants as k
from src.climate import ebm, latitude, scenarios
from src.dynamics import cr3bp, stationkeeping as sk
from src.engineering import budget
from src.optics import shadow

st.set_page_config(
    page_title="L1 Sunshade Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG_FIG = "#070B14"
BG_AX = "#0D1322"
GRID = "#1B263B"
TEXT = "#F1F5F9"
CYAN = "#38BDF8"
GOLD = "#FBBF24"
CORAL = "#FB7185"
EMERALD = "#34D399"

PRESETS = {
    "Baseline Refractive Flyer (Angel 2006)": (1.8, 5.6, 0.10),
    "Ultra-Light Refractive Flyer": (1.8, 2.5, 0.032),
    "Early Glass Screen (Early 1989)": (1.8, 30.0, 0.08),
    "Reflective Metal Foil": (1.8, 40.0, 1.00),
}


def _plotly_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 410) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT)),
        xaxis=dict(title=x_title, gridcolor=GRID, zerolinecolor="#334155"),
        yaxis=dict(title=y_title, gridcolor=GRID, zerolinecolor="#334155"),
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_AX,
        font=dict(color=TEXT),
        legend=dict(bgcolor="rgba(11,17,32,0.85)", bordercolor="#26334D", borderwidth=1),
        margin=dict(l=55, r=25, t=50, b=50),
        height=height,
    )
    return fig


st.title("🛰️ Sun–Earth L1 Space Sunshade — Mission Control")
st.caption(
    "Interactive first-principles simulator coupling Sun–Earth CR3BP dynamics with solar radiation pressure, "
    "limb-darkened penumbra optics, 0-D / 1-D climate models, and orbital launch budgets."
)

# ---- Sidebar Controls ----------------------------------------------------------------
with st.sidebar:
    st.header("Mission Design Parameters")
    preset = st.selectbox("Reference Concept", list(PRESETS.keys()))
    def_f, def_sigma, def_q = PRESETS[preset]

    f_pct = st.slider("Target Insolation Reduction f [%]", 0.5, 3.0, float(def_f), 0.1)
    sigma_g = st.slider("Shade Areal Density σ [g/m²]", 2.0, 60.0, float(def_sigma), 0.5)
    q_eff = st.slider("Radiation-Pressure Efficiency Q", 0.02, 1.00, float(def_q), 0.01)

    st.divider()
    st.subheader("Climate & Deployment")
    ramp_years = st.slider("Deployment Ramp [years]", 5, 40, 20, 5)
    fail_year = st.slider("Termination Shock Year", 60, 140, 100, 5)
    sensitivity_mode = st.radio(
        "Climate Sensitivity (2×CO₂)",
        ["1.1 K (Pure Planck baseline)", "3.0 K (With net climate feedbacks)"],
    )
    ecs = None if "1.1" in sensitivity_mode else 3.0

f_target = f_pct / 100.0
sigma_kg = sigma_g * 1e-3

# ---- Coupled Physics Evaluation ------------------------------------------------------
beta_check = cr3bp.lightness_number(sigma_kg, q_eff)
if beta_check >= 0.35:
    st.error(
        f"Lightness number β = {beta_check:.3f} is too high: solar radiation pressure pushes this shade "
        "too far sunward to maintain a practical Earth-shading equilibrium. Increase σ or reduce Q."
    )
    st.stop()

des = budget.design(f_target, sigma_kg, q_eff)
starship = budget.LAUNCH_VEHICLES[2]
n_starship_self = budget.launches_required(des.mass, starship, transfer="self")
n_starship_chem = budget.launches_required(des.mass, starship, transfer="chemical")
cadence_10yr = budget.launches_per_day(n_starship_self, years=10.0)

# ---- Top KPI Metrics -----------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Equilibrium Distance", f"{des.distance / 1e9:.2f} Gm", f"+{(des.distance - 1.498e9)/1e6:,.0f}k km vs L1")
c2.metric("Blocking Efficiency ε", f"{des.efficiency:.3f}", f"β = {des.beta:.4f}")
c3.metric("Shade Area", f"{des.area / 1e12:.2f} M km²", f"R = {des.disk_radius / 1e3:,.0f} km")
c4.metric("Total Mass", f"{des.mass / 1e9:.1f} Mt")
c5.metric("Starship Flights (self)", f"{n_starship_self:,.0f}", f"{cadence_10yr:.1f}/day for 10 yr")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Orbital Dynamics (CR3BP)",
    "2. Shadow Optics (Penumbra)",
    "3. Climate & Termination Shock",
    "4. Engineering & Launch Fleet",
])

# ---- Tab 1: Dynamics -----------------------------------------------------------------
with tab1:
    col_l, col_r = st.columns(2)
    betas = np.linspace(0.0, 0.14, 70)
    dists_gm = [cr3bp.l1_distance_from_secondary(cr3bp.DEFAULT, b) / 1e9 for b in betas]
    efolds = [cr3bp.e_folding_time_days(cr3bp.DEFAULT, b) for b in betas]

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=betas, y=dists_gm, name="Equilibrium distance d(β)", line=dict(color=CYAN, width=3)))
    fig_eq.add_trace(go.Scatter(
        x=[0.0, des.beta],
        y=[dists_gm[0], des.distance / 1e9],
        mode="markers+text",
        text=["Classical L1", "Your Design"],
        textposition="top right",
        marker=dict(size=11, color=[EMERALD, CORAL]),
        name="Operating points",
    ))
    st.plotly_chart(_plotly_layout(fig_eq, "SRP-Displaced Equilibrium vs. Lightness Number β", "Lightness number β", "Distance sunward of Earth [Gm]"), use_container_width=True)

    sys_em = cr3bp.DEFAULT
    amp_nd = 1.8e8 / sys_em.length
    orb_cl = cr3bp.lyapunov_orbit(amp_nd, sys_em.mu, 0.0)
    orb_srp = cr3bp.lyapunov_orbit(amp_nd, sys_em.mu, des.beta)
    _, y_cl = orb_cl.sample(240)
    _, y_srp = orb_srp.sample(240)
    x_cl = cr3bp.l1_position(sys_em.mu, 0.0)
    x_srp = cr3bp.l1_position(sys_em.mu, des.beta)

    with col_l:
        fig_lyap = go.Figure()
        fig_lyap.add_trace(go.Scatter(
            x=(y_cl[0] - x_cl) * sys_em.length / 1e6,
            y=y_cl[1] * sys_em.length / 1e6,
            name="Classical L1 Lyapunov",
            line=dict(color="#94A3B8", dash="dot", width=2),
        ))
        fig_lyap.add_trace(go.Scatter(
            x=(y_srp[0] - x_srp) * sys_em.length / 1e6,
            y=y_srp[1] * sys_em.length / 1e6,
            name=f"SRP Lyapunov (β={des.beta:.3f})",
            line=dict(color=CORAL, width=3),
        ))
        fig_lyap.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(_plotly_layout(fig_lyap, "Planar Lyapunov Orbit Around Equilibrium", "x − x_eq [thousand km]", "y [thousand km]"), use_container_width=True)

    with col_r:
        t_div, sep_m, _ = cr3bp.divergence_from_equilibrium(1e3, sys_em, beta=des.beta, days=210.0, n=300)
        sk_quiet = sk.simulate_impulsive(sys_em, beta=des.beta, interval_days=14.0, beta_noise=0.0, n_trials=60, seed=1)
        fig_div = go.Figure()
        fig_div.add_trace(go.Scatter(x=t_div, y=sep_m / 1e3, name="Uncontrolled drift (1 km nudge)", line=dict(color=CORAL, width=3)))
        fig_div.add_hline(y=sk_quiet.max_excursion / 1e3, line_dash="dash", line_color=EMERALD,
                          annotation_text=f"14-day station keeping ({sk_quiet.dv_per_year:.3f} m/s/yr)")
        fig_div.update_yaxes(type="log")
        st.plotly_chart(_plotly_layout(fig_div, "Exponential Drift Without Station Keeping", "Days after 1 km nudge", "Separation [km]"), use_container_width=True)

# ---- Tab 2: Shadow Optics ------------------------------------------------------------
with tab2:
    lunar_day = st.slider("Lunar Synodic Month Day (Earth–Moon Barycentre Wobble)", 0.0, 29.53, 7.4, 0.25)
    offset_km = (k.EARTH_BARYCENTRE_OFFSET / 1e3) * np.sin(2.0 * np.pi * lunar_day / 29.53)

    col_o1, col_o2 = st.columns(2)
    re_km = k.R_EARTH / 1e3
    r_pen_km = shadow.penumbra_radius_at_earth(des.distance, des.disk_radius) / 1e3
    r_grid = np.linspace(0.0, re_km + r_pen_km + 5000.0, 140)
    dim_pct = shadow.dimming_profile(r_grid * 1e3, des.distance, des.disk_radius) * 100.0

    with col_o1:
        lim = 1.45 * re_km
        ax_vals = np.linspace(-lim, lim, 110)
        XX, YY = np.meshgrid(ax_vals, ax_vals)
        RR_sh = np.hypot(XX + offset_km, YY)
        Z = np.interp(RR_sh, r_grid, dim_pct, right=0.0)
        Z = np.where(np.hypot(XX, YY) <= re_km, Z, Z * 0.3)

        fig_hm = go.Figure(data=go.Heatmap(
            x=ax_vals, y=ax_vals, z=Z,
            colorscale=[[0.0, "#0B1324"], [0.4, "#0284C7"], [0.8, "#38BDF8"], [1.0, "#FBBF24"]],
            zmin=0.0, zmax=max(3.0, float(dim_pct.max() * 1.1)),
            colorbar=dict(title="Dimming [%]"),
        ))
        th = np.linspace(0, 2 * np.pi, 120)
        fig_hm.add_trace(go.Scatter(x=re_km * np.cos(th), y=re_km * np.sin(th), name="Earth limb", line=dict(color=CYAN, width=2.5)))
        fig_hm.add_trace(go.Scatter(x=-offset_km + r_pen_km * np.cos(th), y=r_pen_km * np.sin(th),
                                    name="Penumbra edge", line=dict(color=GOLD, dash="dash", width=1.8)))
        fig_hm.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(_plotly_layout(fig_hm, f"2-D Penumbra on Earth (Day {lunar_day:.1f}, Offset {offset_km:+.0f} km)", "x [km]", "y [km]"), use_container_width=True)

    with col_o2:
        p_km = np.linspace(0.0, max(1.35 * re_km, r_pen_km * 1.05), 100)
        prof = np.interp(p_km, r_grid, dim_pct, right=0.0)
        fig_prof = go.Figure()
        fig_prof.add_trace(go.Scatter(x=p_km, y=prof, fill="tozeroy", name="Local dimming [%]", line=dict(color=CYAN, width=3)))
        fig_prof.add_vline(x=re_km, line_dash="dash", line_color=EMERALD, annotation_text="Earth limb")
        fig_prof.add_vline(x=r_pen_km, line_dash="dot", line_color=GOLD, annotation_text="Penumbra edge")
        st.plotly_chart(_plotly_layout(fig_prof, "Radial Dimming Profile (No Total Eclipse Umbra)", "Distance from shadow centre [km]", "Local dimming [%]"), use_container_width=True)

# ---- Tab 3: Climate ------------------------------------------------------------------
with tab3:
    model_ebm = ebm.calibrated_model(sensitivity=ecs)
    runs = scenarios.run_scenarios(model_ebm, ramp_years=float(ramp_years), t_fail=float(fail_year), n_out=601)
    rate_shock = scenarios.max_warming_rate(runs["d) shade fails (termination shock)"])
    rate_base = scenarios.max_warming_rate(runs["a) no shade"])

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_clim = go.Figure()
        colors = [CORAL, EMERALD, CYAN, GOLD]
        dashes = ["solid", "dash", "solid", "solid"]
        for (name, res), col, dsh in zip(runs.items(), colors, dashes):
            fig_clim.add_trace(go.Scatter(x=res.t, y=res.temp - 273.15, name=name, line=dict(color=col, dash=dsh, width=2.6)))
        fig_clim.add_vline(x=fail_year, line_dash="dot", line_color=CORAL,
                           annotation_text=f"Shock: {rate_shock:.2f} K/dec ({rate_shock/rate_base:.1f}×)")
        st.plotly_chart(_plotly_layout(fig_clim, "0-D Global Temperature Pathways (150 Years)", "Simulation year", "Global mean surface T [°C]"), use_container_width=True)

    with col_c2:
        lat_m = latitude.calibrated_latitude_model()
        t_base = lat_m.solve()
        co2_2x = 2.0 * lat_m.co2_ref
        t_warm = lat_m.solve(0.0, co2_2x)
        f_rest = lat_m.shade_fraction_restoring_global_mean(co2_2x)
        t_shaded = lat_m.solve(f_rest, co2_2x)
        resid = t_shaded - t_base

        fig_lat = go.Figure()
        fig_lat.add_trace(go.Scatter(x=lat_m.latitude_deg, y=t_warm - t_base, name="2×CO₂ (no shade)", line=dict(color=CORAL, dash="dash", width=2.2)))
        fig_lat.add_trace(go.Scatter(x=lat_m.latitude_deg, y=resid, name="2×CO₂ + shade (0 mean ΔT)", line=dict(color=CYAN, width=3), fill="tozeroy"))
        fig_lat.add_hline(y=0.0, line_color="#64748B")
        st.plotly_chart(_plotly_layout(fig_lat, "1-D Budyko–Sellers Residual Pattern (Poles Warm, Tropics Cool)", "Latitude [deg]", "Temperature anomaly ΔT [K]"), use_container_width=True)

# ---- Tab 4: Engineering & Launch Fleet -----------------------------------------------
with tab4:
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        rows = []
        for v in budget.LAUNCH_VEHICLES:
            l_self = budget.launches_required(des.mass, v, transfer="self")
            l_chem = budget.launches_required(des.mass, v, transfer="chemical")
            rows.append({
                "Launch Vehicle": v.name,
                "LEO Payload [t]": int(v.payload_leo_kg / 1e3),
                "Launches (self-propelled)": f"{l_self:,.0f}",
                "Launches (chemical stage)": f"{l_chem:,.0f}",
                "Flights/day (10-yr build, self)": f"{budget.launches_per_day(l_self, 10.0):.1f}",
            })
        st.subheader("Launch Fleet Scale for Your Design")
        st.dataframe(rows, use_container_width=True, hide_index=True)

        cost_per_kg = st.number_input("Assumed Launch Cost to LEO [USD/kg]", min_value=50.0, max_value=5000.0, value=200.0, step=50.0)
        c_self = budget.launch_cost(des.mass, cost_per_kg, "self") / 1e12
        c_chem = budget.launch_cost(des.mass, cost_per_kg, "chemical") / 1e12
        st.info(f"Estimated launch cost at **${cost_per_kg:,.0f}/kg**: **${c_self:.2f} trillion** (self-propelled) or **${c_chem:.2f} trillion** (chemical escape stage).")

    with col_e2:
        sens = budget.sensitivity()
        ordered = sorted(sens.items(), key=lambda kv: abs(kv[1][0]))
        labels = [k_n for k_n, _ in ordered]
        vals = [v[0] for _, v in ordered]
        fig_sens = go.Figure(go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=[CYAN if v >= 0 else EMERALD for v in vals],
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
        ))
        st.plotly_chart(_plotly_layout(fig_sens, "Baseline Mass Sensitivity Elasticities (∂ ln M / ∂ ln p)", "Logarithmic elasticity", "Parameter"), use_container_width=True)
