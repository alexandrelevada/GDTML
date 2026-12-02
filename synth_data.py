import numpy as np
def two_rolls(n_per=1000, a=1.0, H=20.0, t0=2*np.pi, t1=5*np.pi, seed=0):
    """Two interleaved Swiss rolls (radius a*t and a*(t+pi)); radial gap between adjacent layers of
    different rolls = pi*a. Density along the roll ~ 1 + 0.8 sin(1.5 t) (per unit area)."""
    rng = np.random.default_rng(seed); X, y = [], []
    for lab, off in [(0, 0.0), (1, np.pi)]:
        pts = []
        while len(pts) < n_per:
            t = rng.uniform(t0, t1); r = a * (t + off)
            # accept w.r.t. area element (∝ r) and the non-uniform density
            if rng.uniform() < (r / (a * (t1 + np.pi))) * (1 + 0.8 * np.sin(1.5 * t)) / 1.8:
                z = rng.uniform(0, H); pts.append((r * np.cos(t), z, r * np.sin(t)))
        X.append(np.array(pts)); y.append(np.full(n_per, lab))
    return np.vstack(X), np.concatenate(y)
