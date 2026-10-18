# Memory as a probe of hidden chemical driving from a single observable

Code for the paper by Ruocun Ou (Nanyang Normal University). The scripts regenerate every
number and figure in the paper and its Supplementary Material. The two experimental data sets
(CFTR and HP35) are not included and have to be obtained from their original sources (see below).

## Setup

The code was run with Python 3.12 and also tested with Python 3.13.

```sh
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

From this directory:

```sh
python run.py all
```

This runs the theory checks, the kinesin calculations, the repeated-sampling studies and
Figures 1–4 and C1, and takes about 8 minutes on a laptop; most of it is the repeated
sampling. Results are written to `output/` (JSON and NPZ files) and the figures to `output/figures/`.
The groups can also be run separately, in this order:

```sh
python run.py theory         # under a minute
python run.py kinesin        # about 1 min
python run.py calibration    # about 6 min
python run.py figures
```

`figures` needs the outputs of the other three groups. Any single script can be run on its own,
for example `python -m kinesin.scan`; `theory/variation_enclosure.py` needs the output of
`kinesin/scan.py`.

## What is where

| Script | Content |
|---|---|
| `theory/four_state.py` | four-state network with real spectrum and complex memory poles (Fig. 1a) |
| `theory/network_scatter.py` | both channels on 749 random networks (Fig. 2) |
| `theory/network_checks.py` | Theorems 1 and 2 on 2854 random networks; complex memory poles in 112 of 1839 networks with a real spectrum |
| `theory/variation_networks.py` | Theorem 3 on 300 further random networks |
| `theory/three_state_ring.py` | driven three-state ring: real memory pole, exponentially small variation excess |
| `theory/five_state_example.py` | five-state ring with real spectrum and complex macrostate-kernel residues |
| `theory/driven_checks.py` | exact rational four-state example; sector, Schur and variation checks; exceptional point; paired Hankel test; binning |
| `theory/equilibrium_checks.py` | equilibrium kernel structure on two sets of 400 reversible networks, identities on 300 driven networks, driven rings, four-state model in three time conventions, LMIs, free-diffusion interface, truncation |
| `theory/lumped_checks.py` | sector bound on 600 multicycle graphs, three-macrostate equivalence (4000 networks), strengthened angle bound |
| `theory/two_state_equivalence.py` | two-macrostate equivalence on 20000 driven networks |
| `theory/sharp_interface.py` | four-well diffusion: grid convergence and the t^(-3/2) short-time law |
| `theory/variation_enclosure.py` | two-sided numerical bounds on the full total variation |
| `kinesin/scan.py` | parameters, cycle affinities and model-based certificates over ATP for all 31 binary readouts (Fig. 3, parameter-sensitivity table) |
| `kinesin/pair_design.py` | independent-pair certificates (Fig. 4b) |
| `kinesin/long_traces.py` | single data sets of 100 long traces: variation channel and zero channel |
| `kinesin/calibration.py` | coverage and power of the finite-data certificates, 15 designs (Fig. C1a,b) |
| `kinesin/calibration_long.py` | confidence-box certificate for long records (Fig. 4a) |
| `kinesin/pair_calibration.py` | coverage of the asymptotic independent-pair certificate |
| `kinesin/exposure.py` | exposure-integrated binary readout (Fig. C1c,d) |
| `kinesin/zero_fits.py` | recovering memory poles by matrix-pencil fits, with and without perturbations |
| `kinesin/zero_thresholds.py` | sensitivity of the zero channel to the threshold for numerically dark modes |
| `kinesin/modal_checks.py` | modal formulas against matrix exponentials and direct quadrature |
| `cftr/` | CFTR file properties, primary analysis, paired test, stationarity and exploratory diagnostics (Fig. 5) |
| `hp35/` | HP35 equilibrium control, coring and kernel-cutoff selection |
| `figures/` | plotting scripts for Figures 1–5 and C1 |

Shared code is in `core/`: the Mori projection (`mori.py`), the kinesin network (`kinesin.py`),
the Hankel witness and grid-variation bound (`inference.py`), the bootstrap bounds (`stats.py`),
the streaming trajectory simulator used for long records (`sampler.py`), lumping of Markov
generators (`lumping.py`) and the matrix-pencil fit (`pencil.py`).

All random numbers come from fixed seeds, so rerunning the scripts on the same machine gives
identical output. On a different machine the results agree to rounding error, with one
exception: unstable zero-channel fits (the over-parameterized matrix-pencil fits in
`kinesin/zero_fits.py` and the noisy fits in `kinesin/long_traces.py`) are ill-conditioned, and the
spurious ratios they produce depend on the linear-algebra library.

## CFTR data

Download `Levring-2023-CFTR-data.zip` (about 860 MB) from Zenodo,
https://doi.org/10.5281/zenodo.20823191 (Levring et al., Nature 616, 606 (2023); CC BY 4.0).
Only the eight files `CFTR/raw/WT_3mM_ATP/expt_1.txt` to `expt_8.txt` are used, and they are read
directly from the ZIP and checked against their SHA-256 checksums. Either put the ZIP file in `cftr/`, or point `CFTR_DATA` to it or to a folder
that contains the eight extracted files:

```sh
export CFTR_DATA=/path/to/Levring-2023-CFTR-data.zip
python run.py cftr        # about 1 min
```

The primary analysis (`cftr/analysis.py`) follows the protocol described at the top of that file.
It should report 4055 molecules, c(0.1 s) = 0.848000 and c(2 s) = 0.733672.
`cftr/exploratory.py` contains the additional diagnostics, which are not part of that protocol.

## HP35 data

The 300 µs villin headpiece trajectory (Piana, Lindorff-Larsen and Shaw, PNAS 109, 17845 (2012))
is available from D. E. Shaw Research on request; the 12-macrostate assignment is from Nagel,
Sartore and Stock, J. Chem. Theory Comput. 19, 3391 (2023). Point `HP35_DATA` to the directory
that contains the macrostate trajectory file named in `hp35/common.py`:

```sh
export HP35_DATA=/path/to/hp35
python run.py hp35        # about 2 min
```
