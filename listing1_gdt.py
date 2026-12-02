import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import kneighbors_graph

def gdt(X, k=30, c_h=2.0, d=2, F=None, centred=False):
    n = len(X)
    G = kneighbors_graph(X, k, mode="distance")              # step 1: k-NN graph
    h = c_h * np.median(G.max(axis=1).toarray())              # step 3: h = c_h med r_k
    G = G.maximum(G.T)                                        # symmetric version
    Dg = dijkstra(G, directed=False, limit=h)                 # step 2: truncated
    K = np.clip(1 - (Dg / h) ** 2, 0, None)                   #   Dijkstra (dense here
    np.fill_diagonal(K, 0)                                    #   for brevity); K_ii = 0
    q = K.sum(1)                                              # step 4: degrees q_i
    A = K / q[None, :]                                        #   alpha = 1: K_ij / q_j
    Wt = A / A.sum(1, keepdims=True)                          # step 5: random step w_ij
    Y = X if F is None else F                                 # optional feature map F
    cK = 1.0 / (d + 4)                                        # c_K for K(t) = (1-t)_+
    P = np.empty((n, Y.shape[1], Y.shape[1]))
    for i in range(n):                                        # step 6: second moments
        j = np.flatnonzero(Wt[i])
        Z = (Y[j] - Y[i]) * np.sqrt(Wt[i, j])[:, None]
        if centred:
            Z = Z - np.sqrt(Wt[i, j])[:, None] * (Wt[i, j] @ (Y[j] - Y[i]))
        P[i] = Z.T @ Z / (cK * h ** 2)
    lam, U = np.linalg.eigh(P)                                # step 7: read the output
    return P, U[:, :, ::-1][:, :, :d], lam[:, ::-1]           # tensors, tangents, spectra
