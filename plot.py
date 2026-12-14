"""Rebuild the seven figures from the supplied numerical results."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
os.environ.setdefault('MPLBACKEND', 'Agg')
if __name__ == '__main__':
    subprocess.run([sys.executable, 'run.py', 'figures'], cwd=root/'base_code', check=True)
    subprocess.run([sys.executable, '-m', 'figures.cftr_figure'], cwd=root/'base_code', check=True)
    for script in ['channels_figure', 'comparison_figure', 'measurement_figure']:
        subprocess.run([sys.executable, 'code/'+script+'.py'], cwd=root, check=True)
