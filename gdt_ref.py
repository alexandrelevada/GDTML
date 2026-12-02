"""Minimal reference implementation of Geodesic Diffusion Tensor (GDT).

Follows Definition 'GDT' of the paper: symmetric k-NN graph, truncated Dijkstra,
kernel K(t) = (1 - t)_+ on squared graph distances, K_ii = 0, alpha = 1
normalization, row-stochastic random step, normalized second moment.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra, connected_components
from sklearn.neighbors import NearestNeighbors


def knn_graph(X, k):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, ind = nn.kneighbors(X)
    n = len(X)
    rk = dist[:, -1]
    rows = np.repeat(np.arange(n), k)
    W = sparse.csr_matrix((dist[:, 1:].ravel(), (rows, ind[:, 1:].ravel())), shape=(n, n))
    W = W.maximum(W.T)  # symmetric k-NN graph
    return W.tocsr(), rk


def graph_distances(W, h, indices=None):
    """Shortest-path distances truncated at radius h (inf beyond)."""
    return dijkstra(W, directed=False, indices=indices, limit=h * (1 + 1e-9))


def gdt(X, k=30, h=None, c_h=2.0, d=None, alpha=1.0, centred=False,
        F=None, geodesic=True, return_all=False):
    """Return the GDT tensors P_i (n x s x s).

    F : optional feature values F(x_i) (n x s); displacements become F_j - F_i
        (push-forward / cometric of the map F). Default F = X.
    geodesic : False gives the Euclidean ablation GDT-E.
    """
    n, D = X.shape
    W, rk = knn_graph(X, k)
    assert connected_components(W)[0] == 1, "k-NN graph is disconnected"
    if h is None:
        h = c_h * np.median(rk)
    rows, cols, vals = [], [], []
    if not geodesic:
        nnr = NearestNeighbors(radius=h).fit(X)
    for start in range(0, n, 1000):
        idx = np.arange(start, min(n, start + 1000))
        if geodesic:
            Dg = graph_distances(W, h, indices=idx)
            r, c = np.nonzero(np.isfinite(Dg)); v = Dg[r, c]
        else:
            dl, il = nnr.radius_neighbors(X[idx])
            r = np.concatenate([np.full(len(a), t) for t, a in enumerate(il)])
            c = np.concatenate(il); v = np.concatenate(dl)
        keep = (idx[r] != c) & (v < h)                 # exclude the reference point
        rows.append(idx[r[keep]]); cols.append(c[keep])
        vals.append(1 - (v[keep] / h) ** 2)            # K(t) = (1 - t)_+
    Kmat = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    q = np.asarray(Kmat.sum(1)).ravel()                 # degrees q_i
    A = Kmat @ sparse.diags(1.0 / q ** alpha)           # K_ij / q_j  (q_i cancels)
    Wt = sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A   # transition probs w_ij
    Wt = Wt.tocsr()
    Y = X if F is None else F
    dK = d if d is not None else 1
    cK = 1.0 / (dK + 4)                                 # for K(t) = (1-t)_+
    s = Y.shape[1]
    P = np.empty((n, s, s))
    mu = Wt @ Y - Y                                     # mean step
    for i in range(n):
        lo, hi = Wt.indptr[i], Wt.indptr[i + 1]
        j, wij = Wt.indices[lo:hi], Wt.data[lo:hi]
        Z = (Y[j] - Y[i]) * np.sqrt(wij)[:, None]
        C = Z.T @ Z
        if centred:
            C -= np.outer(mu[i], mu[i])
        P[i] = C / (cK * h ** 2)
    if return_all:
        return dict(P=P, W=Wt, K=Kmat, q=q, h=h, rk=rk, graph=W, mu=mu)
    return P
