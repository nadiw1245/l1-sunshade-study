# Contributing to `l1-sunshade-study`

Contributions that improve physical fidelity, numerical accuracy, reproducibility, or visualization clarity are welcome.

## Development Workflow

1. Create a feature branch from `main` (for example, `feat/halo-orbits` or `fix/optics-quadrature`).
2. Keep all physical constants in `src/constants.py` (CODATA / IAU SI values only — never tune measured constants).
3. Add or update pytest validation checks in `tests/` verifying conservation laws, analytic limits, or published literature benchmarks.
4. Run the complete test suite locally before opening a pull request:
   ```bash
   pytest -q
   python scripts/run_study.py --no-plots
   ```
5. Open a concise pull request describing the physics motivation, numerical tolerances, and test results.
