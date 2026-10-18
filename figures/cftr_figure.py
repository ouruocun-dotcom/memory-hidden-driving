"""Figure 5 from the output of cftr/analysis.py."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core.paths import output, figure

summary = json.load(open(output('cftr_analysis.json')))
res = summary['results']
lags = np.arange(1, 21) * .1
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.0), layout='constrained')
ex = summary['example']
n = min(150, ex['valid_frames'])
axs[0].plot(np.arange(n) * .1, np.asarray(ex['fret'])[:n], lw=.7, color='teal')
axs[0].set(xlabel='Time (s)', ylabel='Published FRET', title='Representative molecule (expt. 1)')
c = np.array(res['clipped_50']['correlation'])
rad = res['clipped_50']['simultaneous_radius']
axs[1].plot(lags, c[1:], color='teal')
axs[1].fill_between(lags, c[1:] - rad, c[1:] + rad, color='teal', alpha=.2)
axs[1].axhline(0, color='black', lw=.6)
axs[1].set(xlabel='Lag (s)', ylabel='Normalized covariance', title='Fixed 5 s prefixes; 8 experiments')
for W in [50, 100, 200]:
    axs[2].plot(lags, res[f'clipped_{W}']['correlation'][1:], label=f'{W * .1:g} s prefix')
axs[2].axhline(0, color='black', lw=.6)
axs[2].set(xlabel='Lag (s)', ylabel='Normalized covariance', title='Window sensitivity')
axs[2].legend(frameon=False, fontsize=8)
fig.savefig(figure('fig5_cftr.pdf'))
fig.savefig(figure('fig5_cftr.png'), dpi=180)
