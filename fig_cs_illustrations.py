"""Figures created for the computer-science version of the paper:
  figs/fig_motivation.pdf  (Swiss roll shortcut; equal discs -> ellipses)
  figs/fig_pipeline.pdf    (the GDT stages on a folded, non-uniformly sampled spiral)
  figs/fig_pushforward.pdf (Q5: metric of the orthographic chart of a spherical cap)
Usage: python fig_cs_illustrations.py [motivation] [pipeline] [pushforward]
"""
import os
import numpy as np, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from scipy.sparse.csgraph import dijkstra
from gdt_ref import gdt, knn_graph

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, RED = "#1f77b4", "#ff7f0e", "#9a9a9a", "#d62728"
OUT = "figs/"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- Figure: motivation
def fig_motivation():
    fig = plt.figure(figsize=(7.1, 2.35))
    # (a) Swiss roll: Euclidean shortcut vs geodesic
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    n = 2500
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(size=n)); hgt = 12 * rng.uniform(size=n)
    X = np.c_[t * np.cos(t), hgt, t * np.sin(t)]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=2.0, alpha=.6, lw=0)
    ta, tb, yy = 2.0 * np.pi, 4.0 * np.pi, 6.0  # two points on adjacent layers
    pa = np.array([ta * np.cos(ta), yy, ta * np.sin(ta)]); pb = np.array([tb * np.cos(tb), yy, tb * np.sin(tb)])
    ts = np.linspace(ta, tb, 200)
    ax.plot(ts * np.cos(ts), np.full_like(ts, yy), ts * np.sin(ts), color=ORANGE, lw=2, label="geodesic")
    ax.plot(*np.c_[pa, pb], color=RED, lw=2, label="Euclidean")
    ax.scatter(*np.c_[pa, pb], color="k", s=14, depthshade=False)
    ax.view_init(12, -70); ax.set_axis_off()
    geo = 0.5 * (tb * np.sqrt(1 + tb**2) + np.arcsinh(tb) - ta * np.sqrt(1 + ta**2) - np.arcsinh(ta))
    ax.set_title(f"(a) Euclidean {np.linalg.norm(pa-pb):.1f} vs geodesic {geo:.1f}")
    ax.legend(loc="lower left", frameon=False, bbox_to_anchor=(0.0, -0.02))
    # (b)-(c) equal discs on the manifold -> ellipses in coordinates (Tissot indicatrix)
    phi = lambda u, v: np.stack([(1 + 0.9 * u) * np.cos(0.9 * v), (1 + 0.9 * u) * np.sin(0.9 * v)], -1)
    def jac(u, v, e=1e-5):
        return np.stack([(phi(u + e, v) - phi(u - e, v)) / (2 * e), (phi(u, v + e) - phi(u, v - e)) / (2 * e)], -1)
    ax = fig.add_subplot(1, 3, 2); ax2 = fig.add_subplot(1, 3, 3)
    g = np.linspace(-0.8, 0.8, 7); r = 0.09
    for u in g:
        ax.plot([u, u], [-0.9, 0.9], color=GREY, lw=.4); ax.plot([-0.9, 0.9], [u, u], color=GREY, lw=.4)
        ss = np.linspace(-0.9, 0.9, 50)
        c1 = phi(np.full_like(ss, u), ss); c2 = phi(ss, np.full_like(ss, u))
        ax2.plot(*c1.T, color=GREY, lw=.4); ax2.plot(*c2.T, color=GREY, lw=.4)
        for v in g:
            ax.add_patch(Circle((u, v), r, color=BLUE, alpha=.8, lw=0))
            J = jac(u, v); M = J @ J.T; lam, V = np.linalg.eigh(M)
            ax2.add_patch(Ellipse(phi(u, v), 2 * r * np.sqrt(lam[1]), 2 * r * np.sqrt(lam[0]),
                                  angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), color=RED, alpha=.8, lw=0))
    for a, ttl in [(ax, "(b) equal discs on the manifold"), (ax2, r"(c) their images in coordinates $\varphi$")]:
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(ttl); a.spines[:].set_visible(False)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax2.autoscale_view()
    fig.tight_layout(w_pad=0.5)
    fig.savefig(OUT + "fig_motivation.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Figure: pipeline
def fig_pipeline():
    a = 0.35
    s_arc = lambda tt_: 0.5 * a * (tt_ * np.sqrt(1 + tt_**2) + np.arcsinh(tt_))
    tg = np.linspace(3 * np.pi, 5.8 * np.pi, 20000); sg = s_arc(tg); L = sg[-1] - sg[0]
    gap = 2 * np.pi * a; h = 1.25 * gap
    # density along arc length with a strong gradient (period ~ 5h)
    s0 = s_arc(3.6 * np.pi)
    dens = lambda s_: 1 + 0.9 * np.sin(2 * np.pi * (s_ - s0) / (5 * h))
    tt = []
    while len(tt) < 9000:
        t_ = rng.uniform(tg[0], tg[-1]); u = s_arc(t_)
        # rejection sampling w.r.t. arc length: accept with prob dens * |ds/dt| / max
        if rng.uniform() < dens(u) * a * np.sqrt(1 + t_**2) / (1.9 * a * np.sqrt(1 + tg[-1]**2)): tt.append(t_)
    t = np.sort(np.array(tt))
    X = np.c_[a * t * np.cos(t), a * t * np.sin(t)]
    sarc = s_arc(t)
    k = 15
    W, rk = knn_graph(X, k)
    # reference point where the density gradient is largest
    i0 = np.argmin(np.abs(sarc - s0))
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.0)); axs = axs.ravel()
    from matplotlib.collections import LineCollection
    # (a) data + kNN graph, with zoom inset
    ax = axs[0]; Wc = W.tocoo()
    ax.add_collection(LineCollection(np.stack([X[Wc.row], X[Wc.col]], 1), colors=GREY, lw=.3))
    ax.scatter(*X.T, s=1.2, c="k", lw=0)
    ins = ax.inset_axes([0.34, 0.30, 0.34, 0.34])
    zc = X[i0]; zr = 0.3
    ins.add_collection(LineCollection(np.stack([X[Wc.row], X[Wc.col]], 1), colors=GREY, lw=.5))
    ins.scatter(*X.T, s=4, c="k", lw=0); ins.set_xlim(zc[0] - zr, zc[0] + zr); ins.set_ylim(zc[1] - zr, zc[1] + zr)
    ins.set_xticks([]); ins.set_yticks([]); ins.set_aspect("equal"); ins.spines[:].set_visible(True)
    ax.indicate_inset_zoom(ins, edgecolor="k", lw=.5)
    ax.set_title(f"(a) data and symmetric $k$-NN graph ($k={k}$)")
    # (b) truncated Dijkstra from x_i; Euclidean ball for comparison
    ax = axs[1]
    dg = dijkstra(W, indices=i0, limit=h)
    eu = np.linalg.norm(X - X[i0], axis=1) < h
    ax.scatter(*X.T, s=1.2, c="#d0d0d0", lw=0)
    ax.scatter(*X[eu & ~np.isfinite(dg)].T, s=3, c=ORANGE, lw=0, label="in Euclidean ball only")
    m = np.isfinite(dg)
    ax.scatter(*X[m].T, s=3, c=dg[m], cmap="Blues_r", vmin=0, vmax=h * 1.4, lw=0, label=r"graph distance $d_G\leq h$")
    ax.add_patch(Circle(X[i0], h, fill=False, ls="--", lw=.8, color=ORANGE))
    ax.scatter(*X[i0], marker="*", s=70, c="k", zorder=5)
    ax.set_title(r"(b) truncated Dijkstra from $x_i$ (radius $h$)")
    ax.legend(loc="upper left", frameon=False, markerscale=3, bbox_to_anchor=(-0.05, 1.0))
    # (c) distribution of the random step (alpha = 0 vs alpha = 1)
    ax = axs[2]
    R0 = gdt(X, k=k, h=h, d=1, alpha=0.0, return_all=True)
    R1 = gdt(X, k=k, h=h, d=1, alpha=1.0, return_all=True)
    ds = sarc - sarc[i0]; bins = np.linspace(-1, 1, 21); cb = 0.5 * (bins[1:] + bins[:-1])
    nbr = np.abs(ds) < h
    cnt, _ = np.histogram(ds[nbr] / h, bins=bins)
    ax.bar(cb, cnt / cnt.sum() / (bins[1] - bins[0]), width=bins[1] - bins[0], color=GREY, alpha=.3, label="neighbours (density)")
    for R, col, lab, mk in [(R0, ORANGE, r"$\alpha=0$", "o-"), (R1, BLUE, r"$\alpha=1$ (GDT)", "s-")]:
        row = R["W"].getrow(i0); j = row.indices; w = row.data
        hw, _ = np.histogram(ds[j] / h, bins=bins, weights=w)
        ax.plot(cb, hw / (bins[1] - bins[0]), mk, color=col, ms=3, lw=1, label=lab)
        mu = (w * ds[j]).sum() / h
        ax.axvline(mu, color=col, lw=1, ls="--")
        print(lab, "mean step / h", mu)
    uu = np.linspace(-1, 1, 200); kk = np.clip(1 - uu**2, 0, None); kk /= kk.sum() * (uu[1] - uu[0])
    ax.plot(uu, kk, "k:", lw=1, label=r"kernel $K(s^2/h^2)$")
    ax.set_xlabel(r"signed arc length of the step, $s/h$"); ax.set_ylabel("probability density")
    ax.set_title("(c) law of the random step")
    ax.legend(frameon=False, loc="upper left", fontsize=6.3)
    # (d) tensor field
    ax = axs[3]; P = R1["P"]
    ax.scatter(*X.T, s=1.0, c="#c8c8c8", lw=0)
    for i in range(0, len(X), 140):
        lam, V = np.linalg.eigh(P[i]); lam = np.clip(lam, 1e-4, None); sc_ = 0.55
        ax.add_patch(Ellipse(X[i], 2 * sc_ * np.sqrt(lam[1]), 2 * sc_ * np.sqrt(lam[0]),
                             angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fc=BLUE, ec="none", alpha=.8))
    lam = np.linalg.eigvalsh(P)
    ax.set_title(r"(d) output: tensors $\widehat P_i$ drawn as ellipses")
    ax.text(0.0, 0.0, "median eigenvalues:\n" + rf"tangent {np.median(lam[:,1]):.2f}, normal {np.median(lam[:,0]):.3f}",
            transform=ax.transAxes, fontsize=6.5)
    for ax in axs[[0, 1, 3]]:
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    fig.savefig(OUT + "fig_pipeline.pdf", bbox_inches="tight"); plt.close(fig)
    print("pipeline: h", h, "gap", gap, "median eig", np.median(lam, 0), "r_min", a*3*np.pi)

# ---------------------------------------------------------------- Figure: push-forward (hemisphere)
def fig_pushforward():
    tmax = np.deg2rad(70); n = 20000
    z = rng.uniform(np.cos(tmax), 1, n); ph = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(1 - z * z)
    X = np.c_[r * np.cos(ph), r * np.sin(ph), z]; F = X[:, :2]
    R = gdt(X, k=30, c_h=2, d=2, F=F, return_all=True); P = R["P"]; h = R["h"]
    rho = np.linalg.norm(F, axis=1); inner = np.arccos(z) < tmax - h
    H = np.eye(2)[None] - np.einsum("ni,nj->nij", F, F)
    err = np.linalg.norm(P - H, ord=2, axis=(1, 2))
    fig = plt.figure(figsize=(7.1, 2.45))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    sub = rng.choice(n, 3000, replace=False)
    ax.scatter(*X[sub].T, c=X[sub, 2], cmap="viridis", s=1.5, lw=0)
    ax.view_init(20, -60); ax.set_axis_off(); ax.set_title(r"(a) spherical cap in $\mathbb{R}^3$")
    ax = fig.add_subplot(1, 3, 2)
    ax.scatter(*F[sub].T, s=0.6, c="#cfcfcf", lw=0)
    G = np.linalg.inv(P)
    lamG = np.linalg.eigvalsh(G); aniso = np.log(lamG[:, 1] / lamG[:, 0])
    cand = np.nonzero(inner)[0]
    # pick well-spread points
    pick = []
    for i in rng.permutation(cand):
        if all(np.linalg.norm(F[i] - F[j]) > 0.16 for j in pick): pick.append(i)
    cmap = plt.get_cmap("plasma"); vmax = 1.8
    for i in pick:
        lam, V = np.linalg.eigh(G[i]); s = 0.065
        ax.add_patch(Ellipse(F[i], 2 * s / np.sqrt(lam[0]), 2 * s / np.sqrt(lam[1]),
                             angle=np.degrees(np.arctan2(V[1, 0], V[0, 0])),
                             fc=cmap(min(aniso[i] / vmax, 1)), ec="none"))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02); cb.set_label(r"$\log(\lambda_{\max}/\lambda_{\min})$", fontsize=7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    ax.set_title(r"(b) unit balls of $\widehat G_i$ in chart $(x,y)$")
    ax = fig.add_subplot(1, 3, 3)
    ev = np.linalg.eigvalsh(P)
    # project estimated tensor on radial / angular directions
    er = F / np.maximum(rho, 1e-9)[:, None]; et = np.c_[-er[:, 1], er[:, 0]]
    rad = np.einsum("ni,nij,nj->n", er, P, er); tan = np.einsum("ni,nij,nj->n", et, P, et)
    bins = np.linspace(0, rho[inner].max(), 13); c = 0.5 * (bins[1:] + bins[:-1])
    for val, col, lab, mk in [(rad, BLUE, "radial", "o"), (tan, ORANGE, "angular", "s")]:
        mu = [val[inner & (rho >= bins[b]) & (rho < bins[b + 1])].mean() for b in range(12)]
        se = [2 * val[inner & (rho >= bins[b]) & (rho < bins[b + 1])].std() / np.sqrt(((rho >= bins[b]) & (rho < bins[b + 1]) & inner).sum()) for b in range(12)]
        ax.errorbar(c, mu, yerr=se, fmt=mk, ms=3, color=col, label=f"GDT, {lab}")
    rr = np.linspace(0, bins[-1], 100)
    ax.plot(rr, 1 - rr**2, "k--", lw=.9, label=r"exact $1-\rho^2$, $1$")
    ax.plot(rr, np.ones_like(rr), "k--", lw=.9)
    ax.set_xlabel(r"distance to the pole in the chart, $\rho$"); ax.set_ylabel("cometric entry")
    ax.set_title("(c) estimated vs exact cometric"); ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT + "fig_pushforward.pdf", bbox_inches="tight"); plt.close(fig)
    print("pushforward h", h, "median rel err", np.median(err[inner] / np.linalg.norm(H[inner], 2, axis=(1, 2))),
          "bin-avg max dev", max(abs(rad[inner] - (1 - rho[inner]**2)).mean(), abs(tan[inner] - 1).mean()))

if __name__ == "__main__":
    for f in sys.argv[1:] or ["motivation", "pipeline", "pushforward"]:
        globals()["fig_" + f]()
