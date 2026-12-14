"""Figures 1 and 4 from the outputs of the theory/ and kinesin/ scripts."""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core.kinesin import generator
from core.mori import MoriScalar
from core.paths import output, figure
from core.stats import dmu_from_nu

C1, C2, C3, C4 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2, 'legend.frameon': False, 'figure.dpi': 150,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5})


def load(name):
    return json.load(open(output(name)))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(figure(name + '.pdf'))
    fig.savefig(figure(name + '.png'))
    plt.close(fig)


def figure1():
    four = load('four_state.json')
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    micro = sorted([m for m in four['micro'] if m > 1e-9])
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].plot([-m for m in micro], [0] * len(micro), 'x', color=INK, ms=8, mew=2, label='microscopic eigenvalues')
    zz = np.array(four['zeros'])
    ax[0].plot(zz[:, 0], zz[:, 1], 'o', color=C2, ms=8, label='memory poles = zeros of $\\hat c$')
    ax[0].set_xlabel(r'Re $s$')
    ax[0].set_ylabel(r'Im $s$')
    ax[0].set_xlim(-47, -33)
    ax[0].set_ylim(-4.5, 4.5)
    ax[0].legend(fontsize=7, loc='upper right')
    ax[0].set_title('(a) four states: real spectrum, complex memory poles', fontsize=8, color=INK)
    L, _ = generator(316.23)
    f = np.zeros(6)
    f[[0, 1]] = 1.0
    lam, a = MoriScalar(L, f).corr_modes()
    t = np.linspace(0, 0.06, 600)
    c = np.real([np.sum(a * np.exp(-lam * x)) for x in t])
    i = np.argmin(c)
    ax[1].plot(t * 1e3, c, color=C3)
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].plot(t[i] * 1e3, c[i], 'o', color=C2, ms=6)
    ax[1].annotate(f'undershoot  c(t*) = {c[i]:.3f}\n' + r'$\Rightarrow \nu \geq 2|c(t^*)|$', xy=(t[i] * 1e3, c[i]),
                   xytext=(t[i] * 1e3 + 8, 0.35), fontsize=7, color=INK,
                   arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    ax[1].set_xlabel('t (ms)')
    ax[1].set_ylabel(r'$c(t)$')
    ax[1].set_ylim(-0.08, 1.02)
    ax[1].set_title('(b) kinesin network, 316 µM ATP, readout {1,2}', fontsize=8, color=INK)
    save(fig, 'fig1_fourstate')


def figure4():
    pairs = load('pair_design.json')
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for noise, col, label in [(0.0, C3, 'no detector noise'), (0.3, C4, 'detector noise ' + r'$\sigma=0.3$')]:
        totals, quantiles = [], []
        for T in [1., 4., 16.]:
            name = f'calibration_driven_N100_T{T}_s{noise}.npz' if T == 1 else f'calibration_long_T{T}_s{noise}.npz'
            d = np.load(output(name))
            totals.append(100 * T)
            quantiles.append(np.quantile(dmu_from_nu(d['statistics'][:, 3]), [.1, .5, .9]))
            target = float(dmu_from_nu(float(d['nu'])))
        Q = np.array(quantiles)
        ax[0].fill_between(totals, Q[:, 0], Q[:, 2], color=col, alpha=.18, lw=0)
        ax[0].plot(totals, Q[:, 1], 'o-', color=col, ms=5, label=label)
        ax[0].axhline(target, color=col, lw=1, ls='--')
    ax[0].set_xscale('log')
    ax[0].set_ylim(0, 1.25)
    ax[0].set_xlabel('total observation time (molecule·s)')
    ax[0].set_ylabel(r'nominal 95% lower bound on $\Delta\mu$ ($k_BT$)')
    ax[0].legend(fontsize=7, loc='lower right')
    ax[0].set_title('(a) confidence box: median and 10–90% range', fontsize=8, color=INK)
    tv = pairs[0]['tv']
    times = [r['molecule_time_s'] for r in tv]
    ax[1].plot(times, [r['asymptotic_dmu_low_median'] for r in tv], 'o-', color=C1, ms=5, label='asymptotic (CLT)')
    ax[1].plot(times, [r['finite_sample_dmu_low_median'] for r in tv], 's-', color=C2, ms=5, label='finite-sample (Hoeffding)')
    ax[1].axhline(pairs[0]['dmu_low_two_point_exact'], color=INK, lw=1, ls='--')
    ax[1].set_xscale('log')
    ax[1].set_ylim(0, 1.25)
    ax[1].set_xlabel('molecule·s used in independent pairs')
    ax[1].legend(fontsize=7, loc='center right')
    ax[1].set_title('(b) independent-pair design, median of 5 repeats', fontsize=8, color=INK)
    save(fig, 'fig4_finite_data')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', type=int, choices=[1, 4])
    args = parser.parse_args()
    for i in ([args.only] if args.only else [1, 4]):
        globals()[f'figure{i}']()
