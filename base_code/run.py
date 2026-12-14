"""Run groups of scripts in order. Usage: python run.py <group> [<group> ...]

  theory       minimal examples and numerical checks of the theorems
  kinesin      model-based scan, single data sets, zero-channel fits, variation enclosures
  calibration  repeated-sampling studies (slowest part, see README)
  figures      Figures 1, 4 and C1
  cftr         CFTR analyses and Figure 5 (needs the CFTR data)
  hp35         HP35 equilibrium control (needs the HP35 trajectory)
  all          theory, kinesin, calibration and figures

Single scripts can also be run from this directory, e.g. python -m kinesin.scan
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = {
    'theory': ['theory.four_state', 'theory.network_scatter', 'theory.network_checks', 'theory.variation_networks',
               'theory.three_state_ring', 'theory.five_state_example', 'theory.driven_checks', 'theory.equilibrium_checks',
               'theory.lumped_checks', 'theory.two_state_equivalence', 'theory.sharp_interface'],
    'kinesin': ['kinesin.scan', 'kinesin.pair_design', 'kinesin.long_traces', 'kinesin.zero_fits',
                'kinesin.zero_thresholds', 'kinesin.modal_checks', 'theory.variation_enclosure'],
    'calibration': ['kinesin.calibration', 'kinesin.calibration_long', 'kinesin.pair_calibration', 'kinesin.exposure'],
    'figures': ['figures.main_figures', 'figures.calibration_figure'],
    'cftr': ['cftr.format_check', 'cftr.analysis', 'cftr.paired_test', 'cftr.stationarity', 'cftr.exploratory', 'figures.cftr_figure'],
    'hp35': ['hp35.equilibrium_control', 'hp35.coring', 'hp35.cutoff_selection'],
}
GROUPS['all'] = GROUPS['theory'] + GROUPS['kinesin'] + GROUPS['calibration'] + GROUPS['figures']

if __name__ == '__main__':
    names = sys.argv[1:]
    if not names or any(n not in GROUPS for n in names):
        print(__doc__)
        sys.exit(1)
    for name in names:
        for module in GROUPS[name]:
            print(f'\n=== {module}', flush=True)
            start = time.time()
            subprocess.run([sys.executable, '-m', module], cwd=ROOT, check=True)
            print(f'({time.time() - start:.0f} s)', flush=True)
