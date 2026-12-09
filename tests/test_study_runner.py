"""End-to-end integration validation for scripts/run_study.py."""
import json

from scripts import run_study


def test_compute_study_results_consistency():
    summary, _ = run_study.compute_study_results(f_target=0.018)
    assert 1.49e6 < summary["phase1_dynamics"]["classical_l1_distance_km"] < 1.51e6
    assert 0.65 < summary["phase2_optics"]["monthly_efficiency_at_1p5_gm"] < 0.72
    assert 0.014 < summary["phase3_climate"]["shade_fraction_to_cancel_2xco2"] < 0.020
    assert summary["phase3_climate"]["latitude_pole_residual_k"] > 0.1
    assert summary["phase3_climate"]["latitude_equator_residual_k"] < -0.05
    assert len(summary["phase4_engineering"]["designs"]) == 4
    assert summary["phase4_engineering"]["sensitivity"]["f"]["elasticity"] == 1.0


def test_cli_generates_json_and_figures(tmp_path):
    results_file = tmp_path / "summary.json"
    figs_dir = tmp_path / "figs"
    code = run_study.main([
        "--results-path", str(results_file),
        "--figures-dir", str(figs_dir),
    ])
    assert code == 0
    data = json.loads(results_file.read_text(encoding="utf-8"))
    assert data["target_insolation_reduction"] == 0.018
    expected = {
        "01_cr3bp_srp_lyapunov.png",
        "02_penumbra_optics.png",
        "03_climate_response.png",
        "04_mass_sensitivity_budget.png",
    }
    produced = {p.name for p in figs_dir.glob("*.png")}
    assert produced == expected
    assert all(p.stat().st_size > 15_000 for p in figs_dir.glob("*.png"))
