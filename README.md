# Memory as a probe of hidden chemical driving from a single observable

Ruocun Ou | MIT License

## Reproduce the figures

Use Python 3.12 in a virtual environment. Run the commands from the directory containing this file.

    python -m pip install -r requirements.txt
    python plot.py

The saved results suffice for all seven figures. Figures 1, 4, 5 and C1 appear in
`base_code/output/figures/`. Figures 2, 3 and C2 appear in `figures/`.
The Figure 3 script also writes the readout distribution to `results/readout_spread.csv`.
The Figure C2 script writes the measurement summary and covariance diagnostics to `results/`.

## Check the reported numbers

    python code/readout_check.py
    python code/check_pilot_outputs.py
    python code/check_coincidences.py
    python code/check_measurement_outputs.py
    python code/check_exposure_sampler.py

The last two commands require a C compiler accessible as `cc` on macOS or Linux.
The first command compares two readouts at the same ATP concentration (SM A1.1 and C2).
The remaining commands reconstruct coverage from saved arrays, count adjacent
coincidences at 100 ms and compare exposure integration against a Python implementation.
A successful check verifies the calculation. Bootstrap coverage is empirical.
The finite-sample guarantee applies to the independent-pair Hoeffding construction.

## Recompute the model results

Rerunning the analyses replaces corresponding outputs. Work on a copy to retain the supplied values.

    python base_code/run.py theory kinesin calibration
    python code/pole_zero_tv_scan.py
    python code/refine_comparison_tv.py
    python code/certify_spectrum.py
    python code/exact_scan.py

The first command runs the network examples and theory tests, kinesin scans,
matrix-pencil fits, variation enclosures and calibration studies.
The remaining commands rebuild Figure 3 inputs in order.
Use `results/exact_scan.json` for the 651 combinations of concentration and readout.
The rational root counts apply at the sampled concentrations.
Spectral ratios are numerical. The grid variation uses 80-digit modal coefficients
and double-precision grid evaluation. Excess at or below 1e-11 is unresolved and plotted as zero.
The two comparison_scan files preserve the initial and refined grid calculations.

The four-mode fits in `base_code/kinesin/long_traces.py` can depend on the linear algebra library.
A ratio at or above sqrt(3) is outside the six-state model domain.
A null chemical bound indicates an unavailable estimate.

## Recompute lag selection, exposure and negative controls

    python code/pilot_test.py --production
    python code/exposure_population.py
    python code/exposure_calibration.py --production
    python code/coarse_null.py
    python plot.py

The first simulation uses 8 designs with 2,000 data sets each. The exposure simulation
uses 12 designs with 1,000 data sets each. Both use 999 molecule resamples.
The pilot and evaluation sets contain 25 and 75 molecules, respectively.
Omitting the production flag runs smaller examples with separate seeds.
The exposure calculation requires a C compiler and assumes calibrated levels 0 and 1.
The control script prints results for two random streams and pooled Wilson intervals.
Compare with `results/coarse_null.json`.

## External data

Raw recordings and trajectories remain with the data providers.
To recompute Figure 5, set CFTR_DATA to the Levring-2023-CFTR-data.zip archive
from https://doi.org/10.5281/zenodo.20823191 or the folder containing expt_1.txt
through expt_8.txt under CFTR/raw/WT_3mM_ATP. The reader verifies the input hashes.

    python base_code/run.py cftr
    python code/cftr_mixture.py

The primary analysis retains 4,055 molecules. The exploratory mixture fit also
runs directly on the included correlation grid in `base_code/output/cftr_analysis.json`.

For the HP35 equilibrium control, download the public discrete trajectory from
https://raw.githubusercontent.com/moldyn/HP35/master/MPP/hp35.mindists2.gaussian10f_microstates_pcs5_p153.mpp50_transitions.dat.renamed_by_q.pop0.005_qmin0.50.macrotraj_lumped13
and keep the MPP directory. Set HP35_DATA to its parent directory.

    python base_code/run.py hp35
