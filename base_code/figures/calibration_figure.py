"""Supplementary Figure C1 from the outputs of kinesin/calibration.py and kinesin/exposure.py."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core.paths import output, figure

C = json.load(open(output('calibration.json')))
E = json.load(open(output('exposure.json')))
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(2, 2, figsize=(7, 5.5))
for model, col in [('driven', '#2874b8'), ('boundary', '#d55e00')]:
    rows = [x for x in C if x['model'] == model]
    for method, mark, offset in [('signed', 'o', -.08), ('box', 's', .08)]:
        key = method + '_coverage'
        y = np.array([x[key]['rate'] for x in rows])
        err = np.array([[x[key]['rate'] - x[key]['wilson95'][0], x[key]['wilson95'][1] - x[key]['rate']] for x in rows]).T
        label = f'{model}, {method}'
        ax[0, 0].errorbar(np.arange(5) + offset, y, yerr=err, fmt=mark, label=label, color=col,
                          mfc=col if method == 'box' else 'white', capsize=2, markersize=4)
        ax[0, 1].plot(np.arange(5), [x[method + '_positive']['rate'] for x in rows],
                      mark + ('-' if method == 'box' else '--'), label=label, color=col, markersize=4)
for a in ax[0]:
    a.set_xticks(range(5), ['baseline', 'N=25', 'T=0.1', 'noise=.3', 'all three'], rotation=25, ha='right')
    a.set_ylim(0 if a == ax[0, 1] else .85, 1.025)
    a.legend(fontsize=5.5, loc='lower left')
ax[0, 0].axhline(.95, ls='--', lw=1, color='black')
ax[0, 0].set_ylabel('grid-target coverage')
ax[0, 1].set_ylabel('positive-certificate probability')
for sigma, col in [(0, '#2874b8'), (.3, '#d55e00')]:
    rows = [x for x in E if x['noise'] == sigma]
    w = [x['exposure'] * 1000 for x in rows]
    ax[1, 0].plot(w, [x['median_dmu_lower'] for x in rows], 'o-', label=f'noise {sigma}', color=col)
    ax[1, 1].plot(w, [x['coverage'] for x in rows], 'o-', label=f'noise {sigma}', color=col)
rows = [x for x in E if x['noise'] == 0]
ax[1, 0].plot(w, [x['target_dmu'] for x in rows], 'k--', label='population target')
for a in ax[1]:
    a.set_xlabel('exposure (ms)')
    a.set_xscale('log')
    a.legend(fontsize=8)
ax[1, 0].set_ylabel(r'median nominal lower bound ($k_BT$)')
ax[1, 1].set_ylabel('exposure-grid target coverage')
ax[1, 1].axhline(.95, ls='--', color='black', lw=1)
ax[1, 1].set_ylim(.85, 1.01)
for a, title in zip(ax.flat, ['(a) 300 repeats per design', '(b) driven power and boundary error',
                              '(c) 100 molecules, 0.2 s each', '(d) 200 repeats per exposure']):
    a.set_title(title, fontsize=9)
fig.tight_layout()
fig.savefig(figure('figC1_calibration.pdf'))
fig.savefig(figure('figC1_calibration.png'), dpi=160)
