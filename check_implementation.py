"""Sanity checks of the implementations used in the computer-science version of the paper.

1. gdt_ref.py on the unit circle against the bias expansion (tangent 1 - h^2/7, normal 3h^2/28).
2. listing1_gdt.py (Listing 1 of the paper) and gdt.py (full estimator of exp1-exp8) against gdt_ref.py
   on a sphere: identical tensors.
3. Push-forward of a flat square by a linear chart: estimate vs exact A A^T.
Writes results/check_implementation.json.
"""
import json, os
import numpy as np
from gdt_ref import gdt
from listing1_gdt import gdt as gdt_listing
import gdt as gdt_full

os.makedirs("results", exist_ok=True)
out = {}
rng = np.random.default_rng(0)
n = 6000; th = rng.uniform(0, 2 * np.pi, n); X = np.c_[np.cos(th), np.sin(th)]
T = np.c_[-np.sin(th), np.cos(th)]
out["circle"] = []
for h in [0.3, 0.6]:
    P = gdt(X, k=30, h=h, d=1)
    tb = np.einsum("ni,nij,nj->n", T, P, T).mean(); nb = np.einsum("ni,nij,nj->n", X, P, X).mean()
    out["circle"].append(dict(h=h, tangent=tb, tangent_theory=1 - h * h / 7, normal=nb, normal_theory=3 / 28 * h * h))
    print(f"circle h={h}: tangent {tb:.4f} (theory {1-h*h/7:.4f}), normal {nb:.4f} (theory {3/28*h*h:.4f})")

rng = np.random.default_rng(3); n = 3000
z = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(1 - z * z)
X = np.c_[r * np.cos(ph), r * np.sin(ph), z]
P2, U, lam = gdt_listing(X, k=30, c_h=2, d=2); P1 = gdt(X, k=30, c_h=2, d=2)
out["listing_max_abs_diff"] = float(np.abs(P1 - P2).max())
print("Listing 1 vs gdt_ref: max |difference| =", out["listing_max_abs_diff"])
h = gdt(X, k=30, c_h=2, d=2, return_all=True)["h"]
P3 = np.asarray(gdt_full.gdt(X, d=2, k=30, h=h, return_full=True)["full"])
out["gdt_full_max_abs_diff"] = float(np.abs(P1 - P3).max())
print("gdt.py (full estimator) vs gdt_ref: max |difference| =", out["gdt_full_max_abs_diff"])

A = np.array([[2, 0.5], [0, 0.7]]); rng = np.random.default_rng(0)
U2 = rng.uniform(-1, 1, (20000, 2)); X = np.c_[U2, np.zeros(len(U2))]
P = gdt(X, k=30, c_h=2, d=2, F=U2 @ A.T); inner = np.abs(U2).max(1) < 0.8
out["linear_chart"] = dict(estimate=P[inner].mean(0).tolist(), exact=(A @ A.T).tolist())
print("linear chart: estimate", np.round(P[inner].mean(0), 3).tolist(), "exact", (A @ A.T).tolist())
json.dump(out, open("results/check_implementation.json", "w"), indent=1, default=float)
