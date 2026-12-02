"""Edge-level statistics quoted in the k-NN graph section (run after exp10_graphs.py).

* length-stratified AUC: edges split into quintiles of Euclidean length, AUC of the edge length as a
  detector of inter-class edges computed within each quintile (quintiles with < 5 edges of either type
  skipped) and averaged with weights proportional to the number of inter-class edges;
* COIL-20: the two stretching mechanisms (short intra-object edges vs long inter-object edges);
* MNIST: share of very short edges that join two images of the digit 1.
Writes results/graphs/edge_stats.json.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

R = "results/graphs/"
PREFIXES = ["rolls", "coil20", "digits", "mnist", "wine", "iris"]


def load(prefix):
    d = np.load(R + f"{prefix}_graph_data.npz")
    return d["I"], d["J"], d["LE"], d["LG"], d["y"]


def stratified_auc(LE, L, inter, nq=5):
    q = np.quantile(LE, np.linspace(0, 1, nq + 1)); a, w = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (LE >= lo) & (LE <= hi)
        if inter[m].sum() >= 5 and (~inter[m]).sum() >= 5:
            a.append(roc_auc_score(inter[m], L[m])); w.append(inter[m].sum())
    return float(np.dot(a, np.array(w) / sum(w))), len(a)


out = {}
for p in PREFIXES:
    try:
        I, J, LE, LG, y = load(p)
    except FileNotFoundError:
        print("skipping", p, "(run exp10_graphs.py first)"); continue
    inter = y[I] != y[J]; ratio = LG / LE
    sE, nb = stratified_auc(LE, LE, inter); sG, _ = stratified_auc(LE, LG, inter)
    out[p] = dict(auc_E=roc_auc_score(inter, LE), auc_G=roc_auc_score(inter, LG), strat_auc_E=sE, strat_auc_G=sG,
                  strata=nb, stretch_intra=float(np.median(ratio[~inter])), stretch_inter=float(np.median(ratio[inter])))
    print(f"{p:7s} AUC {out[p]['auc_E']:.3f}->{out[p]['auc_G']:.3f} | stratified {sE:.3f}->{sG:.3f} ({nb} strata) | "
          f"median stretch intra {out[p]['stretch_intra']:.2f} inter {out[p]['stretch_inter']:.2f}")

if "coil20" in out:
    I, J, LE, LG, y = load("coil20"); inter = y[I] != y[J]; r = LG / LE; le = LE / np.median(LE)
    c = dict(intra_most_stretched_median_length=float(np.median(le[~inter & (r > 2.5)])),
             inter_most_stretched_median_length=float(np.median(le[inter & (r > 2.5)])),
             corr_log_intra=float(np.corrcoef(np.log(r[~inter]), np.log(LE[~inter]))[0, 1]),
             corr_log_inter=float(np.corrcoef(np.log(r[inter]), np.log(LE[inter]))[0, 1]),
             objects_most_stretched=[int(o + 1) for o in range(20) if np.median(r[(~inter) & (y[I] == o)]) > 2.2])
    q = np.quantile(LE, [0, .25, .5, .75, 1]); c["quartiles"] = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (LE >= lo) & (LE <= hi)
        if inter[m].any() and (~inter[m]).any():
            c["quartiles"].append(dict(range=[float(lo), float(hi)], auc_E=roc_auc_score(inter[m], LE[m]),
                                       auc_G=roc_auc_score(inter[m], LG[m])))
    out["coil20_mechanisms"] = c; print("COIL-20 mechanisms:", json.dumps(c, indent=1))
if "mnist" in out:
    I, J, LE, LG, y = load("mnist"); s = LE / np.median(LE) < 0.65; t = LG / LE > 2.2
    out["mnist_ones"] = dict(short_edges_joining_two_ones=float(np.mean((y[I[s]] == 1) & (y[J[s]] == 1))),
                             most_stretched_joining_two_ones=float(np.mean((y[I[t]] == 1) & (y[J[t]] == 1))))
    print("MNIST:", out["mnist_ones"])
json.dump(out, open(R + "edge_stats.json", "w"), indent=1, default=float)
