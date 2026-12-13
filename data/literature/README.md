# Modified Sod Digitized Density Data

The file `jain_modified_sod_digitized.csv` contains 50 density data points obtained from the Modified Sod density plot of Jain et al. using WebPlotDigitizer. The two columns are `x` (position) and `rho` (density).

The final x-coordinate was adjusted from 1.0000659067333757 to 1.0 to remain within the computational domain. All density values remain unchanged. No extrapolation to x = 0 was performed.

The dataset contains digitized density values rather than original simulation data. The identity of the selected curve and the digitization uncertainty have not been independently verified.

## Reference

Jain, S. S., Agrawal, R., & Moin, P. (2024). Stable, entropy-consistent, and localized artificial-diffusivity method for capturing discontinuities. Physical Review Fluids, 9, 024609.

DOI: https://doi.org/10.1103/PhysRevFluids.9.024609

Preprint: arXiv:2307.03257v1, Section IV.A, Fig. 1(a).

## Comparison Conditions

The published method uses nominally 400 grid points, a smoothed initial discontinuity, second-order central spatial discretization and RK4 time integration. ToroFVM-Python uses 400 cells, a sharp initial discontinuity, first-order spatial and temporal discretization, CFL = 0.5 and gamma = 1.4.

The dataset is used for comparative density analysis, not for direct reproduction or definitive accuracy ranking of the published method.