"""Q5 of the paper (measuring the distortion of an embedding): linear chart of a flat square and
orthographic chart of a spherical cap. Three seeds each. Writes results/exp9_pushforward.json.
"""
import json, os
import numpy as np
from gdt_ref import gdt

os.makedirs("results", exist_ok=True)
res = {"cap": [], "linear": {}}
for seed in [0, 1, 2]:
    rng = np.random.default_rng(seed)
    tmax = np.deg2rad(70); n = 20000
    z = rng.uniform(np.cos(tmax), 1, n); ph = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(1 - z * z)
    X = np.c_[r * np.cos(ph), r * np.sin(ph), z]; F = X[:, :2]
    R = gdt(X, k=30, c_h=2, d=2, F=F, return_all=True); P = R["P"]; h = R["h"]
    rho = np.linalg.norm(F, axis=1); inner = np.arccos(z) < tmax - h
    er = F / rho[:, None]; et = np.c_[-er[:, 1], er[:, 0]]
    rad = np.einsum("ni,nij,nj->n", er, P, er); tan = np.einsum("ni,nij,nj->n", et, P, et)
    off = np.einsum("ni,nij,nj->n", er, P, et)
    bins = np.linspace(0, rho[inner].max(), 13); dev = []
    for b in range(12):
        m = inner & (rho >= bins[b]) & (rho < bins[b + 1])
        dev += [abs(rad[m].mean() - (1 - rho[m] ** 2).mean()), abs(tan[m].mean() - 1), abs(off[m].mean())]
    H = np.eye(2)[None] - np.einsum("ni,nj->nij", F, F)
    rel = np.linalg.norm(P - H, 2, axis=(1, 2))[inner] / np.linalg.norm(H, 2, axis=(1, 2))[inner]
    m_mean = float((R["W"][np.nonzero(inner)[0]] > 0).sum(1).mean())
    res["cap"].append(dict(seed=seed, h=h, neighbours=m_mean, max_bin_deviation=max(dev), median_rel_error=float(np.median(rel))))
    print(f"cap seed {seed}: h={h:.3f}, neighbours {m_mean:.0f}, max bin deviation {max(dev):.3f}, "
          f"median relative error {np.median(rel):.3f}")
A = np.array([[2, 0.5], [0, 0.7]])
for geo in [True, False]:
    est = []
    for seed in [0, 1, 2]:
        rng = np.random.default_rng(seed); U = rng.uniform(-1, 1, (20000, 2)); X = np.c_[U, np.zeros(20000)]
        P = gdt(X, k=30, c_h=2, d=2, F=U @ A.T, geodesic=geo); inner = np.abs(U).max(1) < 0.8
        est.append(P[inner].mean(0))
    est = np.array(est); key = "graph_distances" if geo else "exact_distances"
    res["linear"][key] = dict(mean=est.mean(0).tolist(), sd=est.std(0).tolist())
    print(f"linear chart ({key}): {np.round(est.mean(0), 3).tolist()}, sd {np.round(est.std(0), 3).tolist()}")
res["linear"]["exact"] = (A @ A.T).tolist()
json.dump(res, open("results/exp9_pushforward.json", "w"), indent=1, default=float)
