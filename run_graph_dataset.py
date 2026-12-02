"""Euclidean vs GDT-weighted k-NN graphs for any scikit-learn or OpenML classification dataset.

Usage
-----
    python run_graph_dataset.py DATASET[:VERSION] [options]

DATASET is either one of the scikit-learn datasets
    iris, wine, breast-cancer (or breast_cancer), digits
or the name of an OpenML dataset (downloaded with sklearn.datasets.fetch_openml and cached in
~/scikit_learn_data). ":VERSION" selects an OpenML version (1, 2, ...); without it, the active
version is used. An OpenML dataset can also be given by its numeric id as "id=NUMBER".

Examples
--------
    python run_graph_dataset.py iris
    python run_graph_dataset.py breast-cancer --kk
    python run_graph_dataset.py vehicle
    python run_graph_dataset.py cardiotocography:2 --target NSP
    python run_graph_dataset.py id=1466 --max-samples 2000 --c-h 1.5
    python run_graph_dataset.py vehicle --similarity selftune --layout fa2 --init mds --zoom 1

Pipeline (the same as the k-NN graph section of the paper)
---------------------------------------------------------
1. Features: categorical columns one-hot encoded (or ignored with --drop-categorical), missing values
   imputed with the median, constant
   columns dropped, features standardized (disable with --no-scale); exact duplicate rows removed.
   Large datasets are subsampled with stratification (--max-samples, default 3000), because the spring
   layout costs O(n^2) per iteration.
2. Symmetric k-NN graph: k starts at --k (15) and is increased until the graph is connected, up to
   --k-max (40); if the graph is still disconnected, its components are joined by their shortest
   edges (as for COIL-20 in the paper).
3. Samples without any graph neighbour within the kernel radius h (GDT undefined) are removed.
4. GDT tensors, GDT edge lengths with eps = --eps (0.1), metrics at the edge level (AUC, length-
   stratified AUC, stretching factors) and at the graph level (inter-class weight, spectral ARI,
   layout silhouette and 5-NN accuracy).

Visualization options (the defaults reproduce the protocol of the paper)
------------------------------------------------------------------------
--similarity median|selftune  edge weight exp(-L^2/sigma^2) with sigma = median edge length (default), or
                              exp(-L^2/(sigma_i sigma_j)) with sigma_i = 7th shortest edge at vertex i (local
                              scaling). selftune keeps every vertex attached to its neighbours and avoids the
                              collapse of the layout caused by peripheral vertices with near-zero weights. It
                              also changes the inter-class weight and the ARI (not the AUCs).
--layout spring|fa2|kk        Fruchterman-Reingold (default), ForceAtlas2 in LinLog mode (emphasizes
                              clusters), or Kamada-Kawai (edge lengths as distances; O(n^2) memory, slow
                              above ~3000 vertices).
--init random|mds             seeded random start (default) or classical MDS of the shortest-path distances.
--zoom P                      show only the [P, 100-P] percentile range of the coordinates (display only).
--iterations N                iterations of the spring and ForceAtlas2 layouts (default 300).

Outputs: figs/fig_<name>_<layout>.{pdf,png}, figs/fig_<name>_edges.{pdf,png} (and fig_<name>_kk with --kk),
results/graphs/results_<name>.json, results/graphs/<name>_graph_data.npz, and a summary in the terminal.
"""
import argparse, json, re, sys
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score

SKLEARN = {"iris": "load_iris", "wine": "load_wine", "breast-cancer": "load_breast_cancer",
           "breast_cancer": "load_breast_cancer", "digits": "load_digits"}


# --------------------------------------------------------------------------------------------- data
def parse_name(spec):
    """'name' -> (name, None); 'name:3' -> (name, 3); 'id=1466' -> (None, None, 1466)."""
    if spec.startswith("id="):
        return None, None, int(spec[3:])
    m = re.fullmatch(r"(.+?):(\d+)", spec)
    return (m.group(1), int(m.group(2)), None) if m else (spec, None, None)


def load_dataset(spec, target=None):
    """Return a feature DataFrame, a target Series and a description string."""
    name, version, data_id = parse_name(spec)
    if name is not None and name.lower() in SKLEARN:
        if version is not None:
            print(f"note: version {version} ignored for the scikit-learn dataset '{name}'")
        from sklearn import datasets
        b = getattr(datasets, SKLEARN[name.lower()])(as_frame=True)
        y = b.target.map(dict(enumerate(b.target_names))) if hasattr(b, "target_names") and len(b.target_names) else b.target
        return b.data, y.rename("target"), f"scikit-learn {name}"
    from sklearn.datasets import fetch_openml
    kw = dict(as_frame=True, parser="auto")
    if data_id is not None:
        kw["data_id"] = data_id
    else:
        kw["name"] = name
        kw["version"] = version if version is not None else "active"
    if target is not None:
        kw["target_column"] = target
    b = fetch_openml(**kw)
    X, y = b.data, b.target
    if y is None:
        raise SystemExit("this OpenML dataset has no default target; choose one with --target COLUMN "
                         f"(columns: {', '.join(map(str, X.columns))})")
    if isinstance(y, pd.DataFrame):
        raise SystemExit(f"multi-target dataset; choose one target with --target ({', '.join(y.columns)})")
    desc = f"OpenML '{b.details.get('name')}' version {b.details.get('version')} (id {b.details.get('id')})"
    return X, y, desc


def preprocess(X, y, scale=True, max_samples=3000, seed=0, max_classes=50, drop_categorical=False):
    """Numeric matrix, integer labels and class names; see the module docstring."""
    y = pd.Series(y).reset_index(drop=True); X = X.reset_index(drop=True)
    keep = y.notna().to_numpy(); X, y = X[keep], y[keep]
    if pd.api.types.is_float_dtype(y) and y.nunique() > max_classes:
        raise SystemExit(f"the target looks continuous ({y.nunique()} distinct values): this script needs "
                         "a classification target (use --target to pick another column)")
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    if drop_categorical:
        cat = []
    if not num and not cat:
        raise SystemExit("no usable features (all columns are categorical and --drop-categorical was given)")
    parts = []
    if num:
        N = X[num].astype(float)
        parts.append(N.fillna(N.median()))
    if cat:
        parts.append(pd.get_dummies(X[cat].astype("object").fillna("missing"), dtype=float))
    F = pd.concat(parts, axis=1)
    F = F.loc[:, F.std(ddof=0) > 0]                                  # drop constant columns
    Xn = F.to_numpy(dtype=float)
    if scale:
        Xn = (Xn - Xn.mean(0)) / Xn.std(0)
    classes, yi = np.unique(y.astype(str).to_numpy(), return_inverse=True)
    if len(classes) > max_classes:
        raise SystemExit(f"{len(classes)} classes: too many for this analysis (max {max_classes})")
    _, first = np.unique(Xn, axis=0, return_index=True)               # exact duplicates
    first = np.sort(first); ndup = len(Xn) - len(first); Xn, yi = Xn[first], yi[first]
    info = dict(n_raw=int(len(keep)), n_categorical=len(cat), n_features=int(Xn.shape[1]), duplicates_removed=int(ndup))
    if len(Xn) > max_samples:
        from sklearn.model_selection import train_test_split
        counts = np.bincount(yi)
        strat = yi if counts.min() >= 2 else None
        idx, _ = train_test_split(np.arange(len(Xn)), train_size=max_samples, stratify=strat, random_state=seed)
        idx = np.sort(idx); Xn, yi = Xn[idx], yi[idx]
        info["subsampled_to"] = int(max_samples)
    present = np.unique(yi)                                         # relabel classes still present
    yi = np.searchsorted(present, yi); classes = classes[present]
    return Xn, yi, [str(c) for c in classes], info


# ------------------------------------------------------------------------------------- graph setup
def choose_connectivity(X, k0, k_max):
    from gdt_ref import knn_graph
    for k in range(k0, k_max + 1):
        W, _ = knn_graph(X, k)
        nc = connected_components(W)[0]
        if nc == 1:
            return k, "increase_k", 1
    W, _ = knn_graph(X, k0)
    return k0, "bridge", connected_components(W)[0]


def drop_isolated(X, y, k, c_h, connect):
    """Remove samples whose nearest graph neighbour is farther than h = c_h * median r_k."""
    from gdt_ref import knn_graph
    from graphs import bridge_components
    removed = 0
    while True:
        W, rk = knn_graph(X, k)
        if connect == "bridge":
            W, _ = bridge_components(X, W)
        h = c_h * np.median(rk)
        mins = np.array([W.data[W.indptr[i]:W.indptr[i + 1]].min() for i in range(len(X))])
        iso = mins >= h
        if not iso.any():
            return X, y, removed
        removed += int(iso.sum()); X, y = X[~iso], y[~iso]


def stratified_auc(LE, L, inter, nq=5):
    q = np.quantile(LE, np.linspace(0, 1, nq + 1)); a, w = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (LE >= lo) & (LE <= hi)
        if inter[m].sum() >= 5 and (~inter[m]).sum() >= 5:
            a.append(roc_auc_score(inter[m], L[m])); w.append(inter[m].sum())
    return float(np.dot(a, np.array(w) / sum(w))) if a else float("nan")


# -------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="scikit-learn name, OpenML name, NAME:VERSION or id=NUMBER")
    ap.add_argument("--target", default=None, help="OpenML target column (default: the dataset's default target)")
    ap.add_argument("--k", type=int, default=15, help="initial number of neighbours (default 15)")
    ap.add_argument("--k-max", type=int, default=40, help="largest k tried before bridging components (default 40)")
    ap.add_argument("--c-h", type=float, default=2.0, help="bandwidth h = c_h * median r_k (default 2; 1-1.5 for strongly curved data)")
    ap.add_argument("--eps", type=float, default=0.1, help="regularization of the local metric (default 0.1)")
    ap.add_argument("--seeds", type=int, default=3, help="number of layout initializations (default 3)")
    ap.add_argument("--max-samples", type=int, default=3000, help="stratified subsample above this size (default 3000)")
    ap.add_argument("--no-scale", action="store_true", help="do not standardize the features")
    ap.add_argument("--drop-categorical", action="store_true",
                    help="ignore categorical columns instead of one-hot encoding them (one-hot columns create large "
                         "jumps between categories and may split the k-NN graph by category)")
    ap.add_argument("--similarity", choices=["median", "selftune"], default="median",
                    help="edge weights: global median scale (default) or local self-tuning scale")
    ap.add_argument("--layout", choices=["spring", "fa2", "kk"], default="spring",
                    help="spring (Fruchterman-Reingold, default), fa2 (ForceAtlas2 LinLog) or kk (Kamada-Kawai)")
    ap.add_argument("--init", choices=["random", "mds"], default="random",
                    help="initial positions: seeded random (default) or classical MDS of the graph distances")
    ap.add_argument("--zoom", type=float, default=None, metavar="P",
                    help="display only the [P, 100-P] percentile range of the coordinates, e.g. 1")
    ap.add_argument("--iterations", type=int, default=300, help="iterations of spring / ForceAtlas2 (default 300)")
    ap.add_argument("--kk", action="store_true",
                    help="additionally draw Kamada-Kawai layouts with the paper's settings (MDS start, median scale)")
    ap.add_argument("--name", default=None, help="prefix of the output files (default: derived from DATASET)")
    a = ap.parse_args()

    X, y, desc = load_dataset(a.dataset, a.target)
    print(f"{desc}: {X.shape[0]} samples, {X.shape[1]} columns, target '{getattr(y, 'name', 'target')}'", flush=True)
    X, y, names, info = preprocess(X, y, scale=not a.no_scale, max_samples=a.max_samples,
                                   drop_categorical=a.drop_categorical)
    print(f"after preprocessing: n = {len(X)}, D = {X.shape[1]}, classes = {len(names)} "
          f"(counts {np.bincount(y).tolist()}), {info}", flush=True)

    k, connect, ncomp = choose_connectivity(X, a.k, a.k_max)
    if connect == "bridge":
        print(f"graph still disconnected at k = {a.k_max}: using k = {k} and joining its {ncomp} components "
              "by their shortest edges", flush=True)
    X, y, removed = drop_isolated(X, y, k, a.c_h, connect)
    if removed:
        print(f"removed {removed} isolated samples (no graph neighbour within the kernel radius)", flush=True)
        k, connect, _ = choose_connectivity(X, a.k, a.k_max)
        present = np.unique(y); y = np.searchsorted(present, y); names = [names[i] for i in present]

    from graphs import run, kamada_kawai
    prefix = a.name or re.sub(r"[^A-Za-z0-9]+", "_", a.dataset).strip("_").lower()
    res = run(X, y, names, prefix, k0=k, c_h=a.c_h, eps_main=a.eps, seeds=tuple(range(a.seeds)),
              point_size=4 if len(X) > 1000 else 12, connect=connect, similarity=a.similarity,
              layout=a.layout, init=a.init, zoom=a.zoom, iterations=a.iterations,
              extra=dict(dataset=desc, preprocessing=info, isolated_removed=removed, connect=connect))
    if a.kk and a.layout != "kk":
        kamada_kawai(prefix, names, res["k"])

    d = np.load(f"results/graphs/{prefix}_graph_data.npz")
    LE, LG, I, J = d["LE"], d["LG"], d["I"], d["J"]; inter = d["y"][I] != d["y"][J]
    sE, sG = stratified_auc(LE, LE, inter), stratified_auc(LE, LG, inter)
    res.update(strat_auc_E=sE, strat_auc_G=sG)
    json.dump(res, open(f"results/graphs/results_{prefix}.json", "w"), indent=1, default=float)

    E, G = res["euclid"], res["gdt"]
    rows = [("AUC (inter-class edges)", E["AUC"], G["AUC"], "{:.3f}"),
            ("length-stratified AUC", sE, sG, "{:.3f}"),
            ("inter-class weight (%)", E["share"], G["share"], "{:.2f}"),
            ("spectral clustering ARI", E["ARI"][0], G["ARI"][0], "{:.3f}"),
            ("layout silhouette", E["silhouette"][0], G["silhouette"][0], "{:.3f}"),
            ("layout 5-NN accuracy (%)", E["knn_acc"][0], G["knn_acc"][0], "{:.1f}")]
    print("\n" + "=" * 64)
    print(f"{desc}  [similarity={a.similarity}, layout={a.layout}, init={a.init}]\nn = {res['n']}, k = {res['k']}, d_hat = {res['d_hat']}, h = {res['h']:.3f}, "
          f"neighbourhood size {res['m']:.0f}, inter-class edges {100 * res['n_inter'] / res['n_edges']:.1f}%")
    print(f"{'':28s}{'Euclidean':>12s}{'GDT':>12s}")
    for lab, e, g, f in rows:
        print(f"{lab:28s}{f.format(e):>12s}{f.format(g):>12s}")
    print(f"median stretching factor: intra-class {res['ratio_intra']:.2f}, inter-class {res['ratio_inter']:.2f}")
    print(f"figures: figs/fig_{prefix}_{a.layout}.pdf, figs/fig_{prefix}_edges.pdf"
          + (f", figs/fig_{prefix}_kk.pdf" if a.kk and a.layout != "kk" else ""))
    print("=" * 64)


if __name__ == "__main__":
    main()
