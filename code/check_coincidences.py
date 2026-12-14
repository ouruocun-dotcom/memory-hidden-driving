"""Exploratory diagnostic for SM C6. Run with NumPy from any directory."""
from pathlib import Path
import json
import numpy as np

def summarize():
    root = Path(__file__).resolve().parents[1] / 'results'
    out = {}
    for exposure in (0, 1):
        for noise in (0.0, 0.3):
            name = f'production_measurement_dt0.1_avg{exposure}_noise{noise}.npz'
            with np.load(root / name) as z:
                a = z['statistics']
                assert np.all(z['selected_lag'] == 1)
                miss = a[:, 0] > z['target_proxy_nu'] + 1e-12
                out[name] = dict(target_coverage=float((~miss).mean()), joint_coverage=float(a[:,6].mean()))
                if exposure or noise:
                    continue
                # Each molecule contributes nine adjacent pairs from ten frames.
                v = z['test_sufficient']
                assert v.shape == (1000, 75, 3)
                raw = v[:,:,1] * 9
                assert np.max(abs(raw - np.rint(raw))) < 1e-10
                count = np.rint(raw).astype(int).sum(axis=1)
                mu, product, endpoints = v.mean(axis=1).T
                gamma = product - mu * endpoints + mu**2
                np.testing.assert_allclose(gamma, a[:,2], atol=1e-13)
                out['expected_count'] = float(675*(z['latent_mean'].item()**2 + z['true_covariance'][0]))
                out['by_count'] = {}
                for k, label in enumerate(['0','1','2','3+']):
                    mask = np.minimum(count,3) == k
                    out['by_count'][label] = dict(datasets=int(mask.sum()), misses=int(miss[mask].sum()),
                        median_covariance_halfwidth=float(np.median(a[mask,4])))
    return out

if __name__ == '__main__':
    print(json.dumps(summarize(), indent=2))
