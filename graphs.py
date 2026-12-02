"""k-NN graph experiments of the paper ("How local metrics reshape a k-NN graph").

Euclidean vs GDT-weighted k-NN graph: edge lengths, spring layouts, Kamada-Kawai layouts.

GDT (paper's Definition): symmetric k-NN graph, truncated Dijkstra, K(t) = (1-t)_+, K_ii = 0,
alpha = 1 normalization, P_i = Z_i^T Z_i / (c_K h^2).  Edge length (trapezoidal rule)
  L_G = 0.5 (sqrt(d^T M_i d) + sqrt(d^T M_j d)),   M_i = (P_i + eps I)^{-1},
applied through the SVD of Z_i (no D x D matrix is formed):
  d^T M_i d = sum_r (v_r^T d)^2/(s_r^2 + eps) + (|d|^2 - sum_r (v_r^T d)^2)/eps.
"""
import json, os, time
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, silhouette_score, adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.cluster import SpectralClustering
from gdt_ref import knn_graph

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9})


def bridge_components(X, W):
    """Connect the components of W with the shortest edges between them (minimum spanning tree over
    components, as in ISOMAP implementations). Returns the augmented graph and the added edges."""
    from scipy.spatial.distance import cdist
    from scipy.sparse.csgraph import minimum_spanning_tree
    nc, lab = connected_components(W)
    if nc == 1:
        return W, []
    best = {}
    comps = [np.nonzero(lab == c)[0] for c in range(nc)]
    Cd = np.full((nc, nc), np.inf)
    for a in range(nc):
        for b in range(a + 1, nc):
            Dab = cdist(X[comps[a]], X[comps[b]])
            u, v = np.unravel_index(np.argmin(Dab), Dab.shape)
            Cd[a, b] = Dab[u, v]; best[(a, b)] = (comps[a][u], comps[b][v], Dab[u, v])
    T = minimum_spanning_tree(np.where(np.isfinite(Cd), Cd, 0)).tocoo()
    added = [best[(min(a, b), max(a, b))] for a, b in zip(T.row, T.col)]
    W = W.tolil()
    for u, v, d in added:
        W[u, v] = d; W[v, u] = d
    return W.tocsr(), added


def run(X, y, names, prefix, results_dir="results/graphs/", figs_dir="figs/", k0=15, c_h=2.0,
        eps_main=0.1, seeds=(0, 1, 2), eps_grid=(0.03, 0.1, 0.3, 1.0, 3.0), point_size=4, d_hat=None,
        extra=None, connect="increase_k", similarity="median", layout="spring", init="random", zoom=None,
        iterations=300):
    """Build the k-NN graph (k0, increased until connected, or components bridged), estimate the GDT
    tensors, re-weight the edges and evaluate both graphs. Saves results_dir/results_<prefix>.json,
    results_dir/<prefix>_graph_data.npz and figs_dir/fig_<prefix>_{<layout>,edges}.{pdf,png}.

    similarity : "median"   w = exp(-L^2 / sigma^2), sigma = median edge length (paper default);
                 "selftune" w = exp(-L^2 / (sigma_i sigma_j)), sigma_i = 7th shortest edge at vertex i
                 (local scaling, Zelnik-Manor & Perona 2004). Affects the inter-class weight, the ARI and
                 the spring/ForceAtlas2 layouts; the AUCs depend only on the lengths.
    layout     : "spring" (Fruchterman-Reingold, edge weights as spring stiffness; paper default),
                 "fa2" (ForceAtlas2 in LinLog mode, edge weights), or
                 "kk" (Kamada-Kawai, edge lengths / median as target distances).
    init       : "random" (seeded random start; paper default) or "mds" (classical MDS of the
                 shortest-path distances of each graph; then all seeds give the same deterministic start).
    zoom       : None or a percentile p in (0, 50): the figure shows the [p, 100-p] range of the vertex
                 coordinates and reports how many vertices fall outside (display only).
    iterations : iterations of the spring and ForceAtlas2 layouts (default 300)."""
    assert similarity in ("median", "selftune") and layout in ("spring", "fa2", "kk") and init in ("random", "mds")
    os.makedirs(results_dir, exist_ok=True); os.makedirs(figs_dir, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
    n = len(X); NC = len(np.unique(y))
    k = k0
    if connect == "bridge":
        W, rk = knn_graph(X, k)
        ncomp = connected_components(W)[0]
        W, added = bridge_components(X, W)
        log(f"k = {k}: {ncomp} components joined by {len(added)} shortest bridging edges "
            f"(lengths {[round(float(a[2]), 2) for a in added]}, median r_k {np.median(rk):.2f})")
    else:
        while True:
            W, rk = knn_graph(X, k)
            if connected_components(W)[0] == 1:
                break
            k += 1
    log("n =", n, "D =", X.shape[1], "classes =", NC, "| k =", k)
    if d_hat is None:
        dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
        T = dist[:, 1:]
        d_hat = int(round(1.0 / np.mean(np.log(T[:, -1:] / T[:, :-1]))))
    cK = 1.0 / (d_hat + 4)
    h = c_h * np.median(rk)
    rows, cols, vals = [], [], []
    for start in range(0, n, 500):
        idx = np.arange(start, min(n, start + 500))
        Dg = dijkstra(W, directed=False, indices=idx, limit=h)
        r, c = np.nonzero(np.isfinite(Dg)); v = Dg[r, c]
        keep = (idx[r] != c) & (v < h)
        rows.append(idx[r[keep]]); cols.append(c[keep]); vals.append(1 - (v[keep] / h) ** 2)
    Kmat = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    q = np.asarray(Kmat.sum(1)).ravel()
    assert (q > 0).all(), "some sample has no neighbour within h"
    A = Kmat @ sparse.diags(1.0 / q)
    Wt = (sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A).tocsr()
    m = np.diff(Wt.indptr)
    log(f"d_hat = {d_hat}, h = {h:.3f}, neighbourhood size mean {m.mean():.0f} (min {m.min()})")

    Wc = sparse.triu(W).tocoo(); I, J = Wc.row, Wc.col
    delta = X[J] - X[I]; LE = np.linalg.norm(delta, axis=1)
    inter = (y[I] != y[J])
    log(f"edges = {len(I)}, inter-class = {inter.sum()} ({100*inter.mean():.1f}%)")
    inc = [[] for _ in range(n)]
    for e, (a, b) in enumerate(zip(I, J)):
        inc[a].append(e); inc[b].append(e)
    inc = [np.array(v) for v in inc]
    quad = {eps: (np.zeros(len(I)), np.zeros(len(I))) for eps in eps_grid}
    top = np.zeros((n, max(d_hat, 1) + 1))
    for i in range(n):
        lo, hi = Wt.indptr[i], Wt.indptr[i + 1]
        j, w = Wt.indices[lo:hi], Wt.data[lo:hi]
        Z = (X[j] - X[i]) * np.sqrt(w / (cK * h ** 2))[:, None]
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        s2 = s ** 2; top[i, :min(len(s2), top.shape[1])] = s2[:top.shape[1]]
        e = inc[i]; dl = delta[e]; p2 = (dl @ Vt.T) ** 2; nrm2 = (dl ** 2).sum(1)
        side = (I[e] == i)
        for eps in eps_grid:
            val = (p2 / (s2 + eps)).sum(1) + (nrm2 - p2.sum(1)) / eps
            quad[eps][0][e[side]] = val[side]; quad[eps][1][e[~side]] = val[~side]
    log("median eigenvalues of P_i:", np.round(np.median(top, 0), 3))

    gl = lambda eps: 0.5 * (np.sqrt(np.maximum(quad[eps][0], 0)) + np.sqrt(np.maximum(quad[eps][1], 0)))
    def sim(L, kk=7):
        if similarity == "median":
            return np.exp(-(L / np.median(L)) ** 2)
        A = sparse.coo_matrix((L, (I, J)), shape=(n, n)); A = (A + A.T).tocsr()
        sig = np.array([np.sort(A.data[A.indptr[i]:A.indptr[i + 1]])[min(kk, A.indptr[i + 1] - A.indptr[i]) - 1]
                        for i in range(n)])
        return np.exp(-L ** 2 / (sig[I] * sig[J]))
    def mat(w):
        M = sparse.coo_matrix((w, (I, J)), shape=(n, n)); return (M + M.T).tocsr()
    def ari(w):
        Aw = mat(w).toarray()
        return [adjusted_rand_score(y, SpectralClustering(NC, affinity="precomputed", random_state=s,
                assign_labels="cluster_qr").fit_predict(Aw)) for s in seeds]
    sens = []
    for eps in eps_grid:
        L = gl(eps); w = sim(L)
        sens.append(dict(eps=eps, auc=roc_auc_score(inter, L), share=100 * w[inter].sum() / w.sum(),
                         ari=float(np.mean(ari(w)))))
        log(sens[-1])

    def mds_start(Ln):
        from scipy.sparse.csgraph import shortest_path
        Dg = shortest_path(mat(Ln), directed=False)
        Jc = np.eye(n) - 1.0 / n; B = -0.5 * Jc @ (Dg ** 2) @ Jc; ev, V = np.linalg.eigh(B)
        Z0 = V[:, -2:] * np.sqrt(np.maximum(ev[-2:], 0))
        Z0 = 2 * (Z0 - Z0.min(0)) / np.maximum(np.ptp(Z0, 0), 1e-12) - 1     # rescale to [-1, 1]
        return {i: Z0[i] for i in range(n)}

    def draw_layout(G, Ln, s):
        start = mds_start(Ln) if init == "mds" else None
        if layout == "spring":
            pos = nx.spring_layout(G, weight="weight", seed=s, iterations=iterations, pos=start)
        elif layout == "fa2":
            pos = nx.forceatlas2_layout(G, pos=start, weight="weight", linlog=True, max_iter=iterations, seed=s)
        else:
            pos = nx.kamada_kawai_layout(G, weight="length", pos=start if start is not None
                                         else nx.random_layout(G, seed=s))
        return np.array([pos[i] for i in range(n)])

    def evaluate(L, name):
        w = sim(L); Ln = L / np.median(L)
        res = {"graph": name, "AUC": roc_auc_score(inter, L), "share": 100 * w[inter].sum() / w.sum()}
        a = ari(w); res["ARI"] = (np.mean(a), np.std(a))
        G = nx.Graph(); G.add_nodes_from(range(n))
        G.add_edges_from((int(i), int(j), dict(weight=float(ww), length=float(ll)))
                         for i, j, ww, ll in zip(I, J, w, Ln))
        sil, acc, lays = [], [], []
        layout_seeds = seeds if not (init == "mds" and layout == "kk") else seeds[:1]   # deterministic
        for s in layout_seeds:
            Z = draw_layout(G, Ln, s); lays.append(Z)
            sil.append(silhouette_score(Z, y))
            acc.append(cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean())
        res["silhouette"] = (np.mean(sil), np.std(sil)); res["knn_acc"] = (100 * np.mean(acc), 100 * np.std(acc))
        log(res)
        return res, lays, w

    LG = gl(eps_main); ratio = LG / LE
    log("stretch L_G/L_E: intra median %.2f, inter median %.2f" % (np.median(ratio[~inter]), np.median(ratio[inter])))
    rE, laysE, wE = evaluate(LE, "Euclidean")
    rG, laysG, wG = evaluate(LG, f"GDT eps={eps_main}")

    cmap = plt.get_cmap("tab10" if NC <= 10 else "tab20")
    def draw(ax, Z, w, title):
        segs = np.stack([Z[I], Z[J]], 1); a = 0.06 + 0.5 * w / w.max()
        ax.add_collection(LineCollection(segs[~inter], colors=[(0.55, 0.55, 0.55, t) for t in a[~inter] * 0.6], lw=0.3))
        ax.add_collection(LineCollection(segs[inter], colors=[(0.85, 0.1, 0.1, min(1, 1.2 * t)) for t in a[inter]], lw=0.5))
        ax.scatter(Z[:, 0], Z[:, 1], c=[cmap(c % cmap.N) for c in y], s=point_size, lw=0, zorder=3)
        for c in range(NC):
            cz = np.median(Z[y == c], 0)
            ax.text(*cz, names[c], fontsize=8 if NC > 10 else 10, weight="bold", ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=cmap(c % cmap.N), lw=1.1, alpha=.85))
        if zoom:
            lo, hi = np.percentile(Z, zoom, 0), np.percentile(Z, 100 - zoom, 0); pad = 0.06 * (hi - lo)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            out_ = int(((Z < lo - pad) | (Z > hi + pad)).any(1).sum())
            ax.text(0.01, 0.01, f"{out_} of {len(Z)} vertices outside the view", transform=ax.transAxes,
                    fontsize=7, color="grey")
            for t_ in ax.texts: t_.set_clip_on(True)
        else:
            ax.autoscale_view()
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for s in ax.spines.values(): s.set_visible(False)
    lname = {"spring": "spring", "fa2": "ForceAtlas2", "kk": "Kamada--Kawai"}[layout]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
    draw(axs[0], laysE[0], wE, f"(a) Euclidean $k$-NN graph ($k={k}$), {lname}\nsilhouette {rE['silhouette'][0]:.2f}, "
         f"inter-class weight {rE['share']:.1f}%")
    draw(axs[1], laysG[0], wG, f"(b) GDT-weighted $k$-NN graph ($\\varepsilon={eps_main}$), {lname}\nsilhouette {rG['silhouette'][0]:.2f}, "
         f"inter-class weight {rG['share']:.1f}%")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figs_dir + f"fig_{prefix}_{layout}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
    bins = np.linspace(0, max((LE / np.median(LE)).max(), (LG / np.median(LG)).max()) * 1.02, 60)
    for ax, L, t in [(axs[0], LE, "(a) Euclidean edge length"), (axs[1], LG, "(b) GDT edge length")]:
        ax.hist(L[~inter] / np.median(L), bins=bins, density=True, alpha=.6, color="grey", label="intra-class")
        ax.hist(L[inter] / np.median(L), bins=bins, density=True, alpha=.6, color="#d62728", label="inter-class")
        ax.set_xlabel("length / median length"); ax.set_title(t); ax.legend(frameon=False)
    ax = axs[2]
    rb = np.linspace(ratio.min(), ratio.max(), 60)
    ax.hist(ratio[~inter], bins=rb, density=True, alpha=.6, color="grey", label="intra-class")
    ax.hist(ratio[inter], bins=rb, density=True, alpha=.6, color="#d62728", label="inter-class")
    ax.set_xlabel(r"$L_{\mathrm{GDT}}/L_{\mathrm{E}}$"); ax.set_title("(c) stretching factor per edge"); ax.legend(frameon=False)
    for a in axs: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figs_dir + f"fig_{prefix}_edges.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)

    np.savez_compressed(results_dir + f"{prefix}_graph_data.npz", I=I, J=J, LE=LE, LG=LG, y=y, layE=laysE[0], layG=laysG[0])
    res = dict(n=n, k=k, d_hat=d_hat, h=h, m=float(m.mean()), n_edges=int(len(I)), n_inter=int(inter.sum()),
               median_eigs=np.median(top, 0).tolist(), euclid=rE, gdt=rG, sens=sens,
               ratio_intra=float(np.median(ratio[~inter])), ratio_inter=float(np.median(ratio[inter])),
               options=dict(similarity=similarity, layout=layout, init=init, zoom=zoom, iterations=iterations,
                            c_h=c_h, eps=eps_main))
    if extra: res.update(extra)
    json.dump(res, open(results_dir + f"results_{prefix}.json", "w"), indent=1, default=float)
    log("done")
    return res


def kamada_kawai(prefix, names, k, results_dir="results/graphs/", figs_dir="figs/"):
    """Kamada-Kawai layouts of a saved graph: edge attribute = length / median length (a distance),
    initialization = classical MDS of the shortest-path distances. Saves fig_<prefix>_kk and
    results_<prefix>_kk.json (normalized stress, layout silhouette and 5-NN accuracy, and the class
    silhouette of the shortest-path distances themselves)."""
    from scipy.sparse.csgraph import shortest_path
    from scipy.spatial.distance import pdist, squareform
    d = np.load(results_dir + f"{prefix}_graph_data.npz")
    I, J, LE, LG, y = d["I"], d["J"], d["LE"], d["LG"], d["y"]
    n = len(y); inter = y[I] != y[J]; NC = len(np.unique(y))
    def layout(L):
        Ln = L / np.median(L)
        A = sparse.coo_matrix((Ln, (I, J)), shape=(n, n)); A = (A + A.T).tocsr()
        Dg = shortest_path(A, directed=False)
        Jc = np.eye(n) - 1.0 / n; B = -0.5 * Jc @ (Dg ** 2) @ Jc; ev, V = np.linalg.eigh(B)
        Z0 = V[:, -2:] * np.sqrt(np.maximum(ev[-2:], 0))
        G = nx.Graph(); G.add_nodes_from(range(n))
        G.add_weighted_edges_from(zip(I.tolist(), J.tolist(), Ln.tolist()), weight="length")
        pos = nx.kamada_kawai_layout(G, weight="length", pos={i: Z0[i] for i in range(n)})
        Z = np.array([pos[i] for i in range(n)])
        Dz = squareform(pdist(Z)); iu = np.triu_indices(n, 1); s = (Dg[iu] * Dz[iu]).sum() / (Dz[iu] ** 2).sum()
        res = dict(stress=float(np.sqrt(((s * Dz[iu] - Dg[iu]) ** 2 / Dg[iu] ** 2).mean())),
                   silhouette=float(silhouette_score(Z, y)),
                   knn_acc=float(100 * cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()),
                   graph_silhouette=float(silhouette_score(Dg, y, metric="precomputed")))
        print(res, flush=True); return Z, res
    ZE, rE = layout(LE); ZG, rG = layout(LG)
    cmap = plt.get_cmap("tab10" if NC <= 10 else "tab20")
    def draw(ax, Z, L, title):
        w = np.exp(-(L / np.median(L)) ** 2); segs = np.stack([Z[I], Z[J]], 1); a = 0.06 + 0.5 * w / w.max()
        ax.add_collection(LineCollection(segs[~inter], colors=[(0.55, 0.55, 0.55, t) for t in a[~inter] * 0.6], lw=0.3))
        ax.add_collection(LineCollection(segs[inter], colors=[(0.85, 0.1, 0.1, min(1, 1.2 * t)) for t in a[inter]], lw=0.5))
        ax.scatter(Z[:, 0], Z[:, 1], c=[cmap(c % cmap.N) for c in y], s=6, lw=0, zorder=3)
        for c in range(NC):
            ax.text(*np.median(Z[y == c], 0), names[c], fontsize=8, weight="bold", ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=cmap(c % cmap.N), lw=1.1, alpha=.85))
        ax.autoscale_view(); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for s in ax.spines.values(): s.set_visible(False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
    draw(axs[0], ZE, LE, f"(a) Euclidean $k$-NN graph ($k={k}$), Kamada--Kawai\n"
         f"silhouette {rE['silhouette']:.2f}, layout 5-NN acc. {rE['knn_acc']:.1f}%")
    draw(axs[1], ZG, LG, f"(b) GDT-weighted $k$-NN graph ($\\varepsilon=0.1$), Kamada--Kawai\n"
         f"silhouette {rG['silhouette']:.2f}, layout 5-NN acc. {rG['knn_acc']:.1f}%")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figs_dir + f"fig_{prefix}_kk.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    json.dump(dict(euclid=rE, gdt=rG), open(results_dir + f"results_{prefix}_kk.json", "w"), indent=1)
