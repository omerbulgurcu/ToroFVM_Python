# ToroFVM-Python

A Python-based, first-order conservative finite volume solver for the one-dimensional compressible Euler equations. The project compares numerical fluxes in terms of accuracy, shock-capturing capability, conservation, grid sensitivity and computational cost, following the framework of Toro (2009).

## Numerical methods

- **Riemann solvers:** Rusanov (1), HLL (2), HLLC (3) and exact Godunov (4).
- **Discretization:** first-order finite volume scheme, ideal gas (γ = 1.4), adaptive CFL-based time stepping.
- **Benchmarks:** Sod, Modified Sod, Strong Shock, Stationary Contact, Moving Contact and Smooth Advection; additional uniform-flow verification.
- **Grid study:** 100–1600 cells, baseline CFL = 0.5; additional CFL = 0.2 and 0.8 tests for shock-tube cases.

## Verification and analysis

Numerical solutions are compared against exact cell-averaged reference solutions using L1, L2 and L∞ errors. The analysis includes convergence rates, conservative inter-grid differences, mass/momentum/energy balance, wave thickness, boundary sensitivity and runtime.

The included results contain **144 successful simulation runs**, with a maximum normalized conservation residual of approximately 2.22 × 10⁻¹⁴. Modified Sod density profiles are also compared with 50 digitized points from Jain et al. (2024). This literature comparison is indicative, not a direct reproduction or definitive accuracy ranking.

![Modified Sod density comparison](figures/literature/ModifiedSod_overall.png)

## Getting started

From the project directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

| Command | Purpose |
| --- | --- |
| `python main.py` | Run a single case (edit settings in `main.py`) |
| `python main.py --all` | Reproduce the full simulation and analysis suite |
| `python main.py --postprocess` | Regenerate literature and mesh analyses from saved results |
| `python main.py --literature` | Run only the literature comparison |
| `python main.py --mesh` | Run only the mesh sensitivity analysis |
| `python tests.py` | Run verification checks (see note below) |

## Project structure

```text
main.py       # Experiment configuration and entry point
solver.py     # Finite volume solver and numerical fluxes
exact.py      # Exact Riemann solver
analysis.py   # Error analysis, postprocessing and plotting
tests.py      # Verification checks
requirements.txt
data/        # Digitized literature data and provenance
results/     # Numerical profiles and analysis tables (CSV)
figures/     # Plots (PNG and SVG)
```

**Reproducibility note:** The supplied archive lacks `data/literature/Default Dataset(1).csv`, which is required by the final postprocessing test. The processed density dataset is included.

## AI Assistance

The Python implementation, numerical analysis scripts, and visualization tools were developed with the assistance of OpenAI's ChatGPT.

The project focuses on understanding, implementing, and evaluating numerical methods for compressible flow, based on established scientific literature.

## References

- Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. Springer. [DOI](https://doi.org/10.1007/978-3-540-49834-6)
- Jain, S. S., Agrawal, R., & Moin, P. (2024). Stable, entropy-consistent, and localized artificial-diffusivity method for capturing discontinuities. *Physical Review Fluids*, 9, 024609. [DOI](https://doi.org/10.1103/PhysRevFluids.9.024609)
