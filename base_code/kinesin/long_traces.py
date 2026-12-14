"""Single simulated data sets of 100 long stationary traces (1, 4 and 16 s per molecule).

Variation channel: two-point grid {0, t*} with t* at the exact correlation minimum; covariances about
the global mean, normalized by the lag-0 estimate; one-sided bound from a basic molecule bootstrap
(300 resamples) that keeps the original mean fixed.
Zero channel: matrix-pencil fit of the pooled covariance on lags >= 1 with effective order four;
the fitted zero closest to the exact largest-ratio zero is used, so this is a best case for the
zero channel rather than a data-only procedure.
Readouts: 316 uM ATP with states {1,2}, and 31.6 uM ATP with states {1,4,5,6}; noise 0 or 0.3.
"""
import json
import math
import numpy as np
import scipy.linalg as sl
from core.kinesin import generator, chemical_potential, dmu_lower
from core.mori import MoriScalar, zeros_from_modes
from core.paths import output
from core.pencil import matrix_pencil

rng = np.random.default_rng(777)


def traces(L, f, dt, nsteps, nmol, noise):
    P = sl.expm(L * dt)
    cum = np.cumsum(P, axis=0)
    w, v = np.linalg.eig(L)
    pi = np.real(v[:, np.argmin(np.abs(w))])
    pi /= pi.sum()
    s = rng.choice(len(pi), size=nmol, p=pi)
    X = np.empty((nmol, nsteps), np.float32)
    for k in range(nsteps):
        X[:, k] = f[s]
        r = rng.random(nmol)
        s = np.minimum((r[:, None] > cum[:, s].T).sum(1), len(pi) - 1)
    if noise > 0:
        X += noise * rng.standard_normal(X.shape).astype(np.float32)
    return X


def molecule_autocovariance(X, maxlag):
    """Per-molecule lagged products about the global mean (FFT), lags 0..maxlag, and their counts."""
    Xc = X - X.mean()
    n = Xc.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(Xc, nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :maxlag + 1]
    return ac, (n - np.arange(maxlag + 1))


def run(case, durations, nmol, noise, nboot=300):
    L, w = generator(case['ATP'])
    dmu = chemical_potential(case['ATP'])
    f = np.zeros(6)
    f[[i - 1 for i in case['obs']]] = 1.0
    M = MoriScalar(L, f)
    lam, a = M.corr_modes()
    zeros = M.chat_zeros()
    zstar = zeros[np.argmax(np.abs(zeros.imag) / np.abs(zeros.real))] if len(zeros) else None
    ts = np.linspace(0, 10 / np.min(np.abs(lam.real)), 20001)
    c = np.real(np.exp(-np.outer(ts, lam)) @ a)
    tstar = float(ts[np.argmin(c)])
    cmin = float(c.min())
    dt, maxlag, order = case['dt'], case['maxlag'], case['order']
    j = int(round(tstar / dt))
    results = []
    for T in durations:
        X = traces(L, f, dt, int(T / dt), nmol, noise)
        ac, cnt = molecule_autocovariance(X, max(maxlag, j))

        def statistics(idx):
            g = ac[idx].sum(0) / (cnt * len(idx))
            nu = 2 * max(0.0, -g[j]) / g[0] if cmin < 0 else 0.0
            ratio = 0.0
            status = "fit_failed"
            if zstar is not None:
                try:
                    lm, am = matrix_pencil(g[1:maxlag + 1].astype(float), dt, order)
                    a0 = am * np.exp(lm * dt)
                    zz = zeros_from_modes(lm, a0 / a0.sum())
                    zz = zz[(zz.real < 0) & (np.abs(zz) < 1 / dt)]
                    if len(zz):
                        k = np.argmin(np.abs(zz - zstar))
                        ratio = float(abs(zz[k].imag) / abs(zz[k].real))
                        if not np.isfinite(ratio):
                            raise ValueError("nonfinite zero ratio")
                        status = "no_complex_root" if abs(zz[k].imag)<=1e-8 else "matched"
                    else:
                        status = "no_admissible_root"
                except Exception:
                    ratio = 0.0
            return nu, ratio, status

        nu0, ratio0, status = statistics(np.arange(nmol))
        samples = [statistics(rng.integers(0, nmol, nmol)) for _ in range(nboot)]
        boots = np.array([t[:2] for t in samples])
        from collections import Counter
        counts = Counter(t[2] if t[1] < math.sqrt(3) else "outside_model_domain" for t in samples)
        nu_low = max(0.0, 2 * nu0 - np.quantile(boots[:, 0], 0.95))
        ratio_low = max(0.0, 2 * ratio0 - np.quantile(boots[:, 1], 0.95))
        if max(ratio0,ratio_low)>=math.sqrt(3):
            status="outside_model_domain"
        elif status=="matched" and ratio_low==0:
            status="zero_lower_endpoint"
        valid=status in ("matched","zero_lower_endpoint")
        rec = dict(status=status,bootstrap_counts=dict(counts),total_molecule_seconds=T * nmol, nu_hat=nu0, nu_low=nu_low,
                   dmu_low_variation=dmu_lower(math.sqrt(nu_low * (nu_low + 2))),
                   ratio_hat=ratio0, ratio_low=ratio_low, dmu_low_zero=dmu_lower(ratio_low) if valid else None)
        results.append(rec)
        print(f"  {case['ATP']} uM {case['obs']}, noise {noise}, {T * nmol:5.0f} molecule s: "
              f"nu = {nu0:.4f}, bound {rec['dmu_low_variation']:.3f} kT | fitted ratio {ratio0:.3f}, "
              f"lower {ratio_low:.3f}", flush=True)
    return dict(ATP=case['ATP'], obs=case['obs'], dmu=dmu, exact_ratio=float(abs(zstar.imag) / abs(zstar.real)) if zstar is not None else 0,
                cmin=cmin, tstar=tstar, noise=noise, results=results)


if __name__ == '__main__':
    cases = [dict(ATP=316.23, obs=[1, 2], dt=3.67e-4, maxlag=80, order=4),
             dict(ATP=31.62, obs=[1, 4, 5, 6], dt=1e-3, maxlag=150, order=4)]
    out = []
    for case in cases:
        for noise in [0.0, 0.3]:
            out.append(run(case, durations=[1.0, 4.0, 16.0], nmol=100, noise=noise))
            json.dump(out, open(output('long_traces.json'), 'w'), indent=1,allow_nan=False)
