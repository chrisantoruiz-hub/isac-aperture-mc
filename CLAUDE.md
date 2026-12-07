# isac-aperture-mc

Part of the lab environment; scientific integrity rules: @../lab/CLAUDE.md (charter). Work in a worktree: `../lab/tools/worktree.sh isac <task>`. **Public on GitHub:** commits prompt the PI (hook).

ISAC beam phase-space sampling and gas-cell aperture transmission Monte Carlo. One Python module (`aperture_mc.py`: physics + stdlib HTTP server) and one page (`index.html`, canvas plots).

## Run and test
- `pip install -r requirements.txt` (numpy; scipy optional, needed for the exact offset-beam result) · `python3 aperture_mc.py [--port 9000] [--no-browser]` → http://localhost:8765
- **No test suite yet.** Built-in check: for one aperture and a round beam, `simulate()` is compared with the exact result `analytic()`: centred T = 1 − exp(−R²/2σ²); offset T from the noncentral χ² (scipy `ncx2`).
  - Orchestrator smoke check 2026-12-07 (numpy 2.2.2, scipy 1.15.1): σ = 2 mm, Ø6 mm, 2×10⁶ rays, seeds 2–11. Pulls (MC − exact)/σ_MC had mean 0.22 over 10 seeds; spread ≤ 2.5. Consistent.

## Model, conventions, assumptions
- **Kinematics:** γ = 1 + W/u with W in MeV/u. The ion mass is taken as A·u, ignoring mass excess and electrons; this is a model approximation. u = 931.49410242 MeV (CODATA 2018). Bρ [T·m] = 3.335640952 · p[GeV/c] / q.
- **Emittance:**
  - Quoted emittances are 4×rms by default (selectable). They are divided by 4 to give rms.
  - Geometric emittance: ε = εₙ/(βγ).
  - The longitudinal emittance in keV/u·ns is treated as invariant: a stated assumption.
  - The ISAC defaults (εₙ = 0.2 π mm·mrad; ε_L = 0.55 π keV/u·ns through the DTL) are user-quoted and **not yet sourced**. Cite them before relying on them.
- **Twiss defaults** (α = 0, β = 1 m) are placeholders, as the README says.
- **Transport:** free drift only, with no fields, space charge or gas scattering. Rays are back-traced from the waist (z = 0, cell centre) and must pass both apertures: the entrance (Ø6 mm, z = −105 mm) and the exit (Ø8 mm, z = +105 mm).
- **Statistics:** T = N_pass/N, with binomial error √(T(1−T)/N).
- **RNG:** `numpy.random.default_rng(seed)`.
  - A blank seed means not reproducible. Record the seed for any result that will be quoted.
  - The parameter sweep reuses the same seed at each point (common random numbers). Points are correlated, which smooths the curve, so don't treat them as independent.

## Known open items
- There are no regression tests, so turn the analytic comparison into pytest cases first (Phase 2 validation-first).
- Results carry no run manifest; add `labkit.provenance` when outputs get exported.
