"""Streaming simulation of many sampled stationary Markov trajectories.

Each molecule has its own SplitMix64 random stream, so results do not depend on how the
molecules are batched. Only the running sums needed for the lag-0 and lag-j covariances
are kept, so long records can be simulated without storing the trajectories.
"""
import numpy as np

GOLDEN = np.uint64(0x9e3779b97f4a7c15)
M1 = np.uint64(0xbf58476d1ce4e5b9)
M2 = np.uint64(0x94d049bb133111eb)
OFFSET = np.uint64(0xa0761d6478bd642f)


def _mix(z):
    z = (z ^ (z >> np.uint64(30))) * M1
    z = (z ^ (z >> np.uint64(27))) * M2
    return z ^ (z >> np.uint64(31))


class Streams:
    def __init__(self, seed, count):
        m = np.arange(count, dtype=np.uint64)
        self.state = _mix(np.uint64(seed) ^ _mix(m + OFFSET))

    def uniform(self):
        self.state = self.state + GOLDEN
        return ((_mix(self.state) >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53


def lag_sums(P, pi, f, count, steps, lag, noise, seed):
    """Simulate `count` molecules for `steps` samples with transition matrix P (columns are sources).

    Returns, per molecule, the means of y, y^2, y_k y_{k+lag} and y_k + y_{k+lag},
    where y is the readout f(state) plus optional Gaussian detector noise.
    """
    n = len(pi)
    cdf = np.cumsum(P, axis=0).T[:, :n - 1]
    start = np.cumsum(pi)[:n - 1]
    with np.errstate(over='ignore'):
        rand = Streams(seed, count)
        s = (rand.uniform()[:, None] > start[None, :]).sum(1)
        buf = np.zeros((lag, count))
        sx = np.zeros(count); sxx = np.zeros(count); prod = np.zeros(count); ends = np.zeros(count)
        spare = None
        for k in range(steps):
            y = f[s]
            if noise > 0:
                if spare is None:
                    a = np.sqrt(-2 * np.log(rand.uniform()))
                    b = 2 * np.pi * rand.uniform()
                    z, spare = a * np.cos(b), a * np.sin(b)
                else:
                    z, spare = spare, None
                y = y + noise * z
            sx += y
            sxx += y * y
            if k >= lag:
                old = buf[k % lag]
                prod += old * y
                ends += old + y
            buf[k % lag] = y
            s = (rand.uniform()[:, None] > cdf[s]).sum(1)
    return np.column_stack([sx / steps, sxx / steps, prod / (steps - lag), ends / (steps - lag)])
