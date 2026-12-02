"""Section "How local metrics reshape a k-NN graph": Euclidean vs GDT-weighted k-NN graphs.

Usage: python exp10_graphs.py [rolls] [rolls_ch15] [coil20] [coil20_ch2] [mnist] [digits] [wine] [iris]
(no argument = all). Run download_data.py first for mnist and coil20.
Outputs: results/graphs/results_<prefix>.json, results/graphs/<prefix>_graph_data.npz,
         figs/fig_<prefix>_spring.pdf, figs/fig_<prefix>_edges.pdf, and for coil20 figs/fig_coil20_kk.pdf.
Paper figures: fig_rolls_spring.pdf, fig_coil20_kk.pdf, fig_coil20_edges.pdf.
"""
import sys
import numpy as np
from graphs import run, kamada_kawai
from synth_data import two_rolls


def coil20_data():
    d = np.load("data/coil20_128.npz")
    X = d["X"].astype(np.float64).reshape(-1, 32, 4, 32, 4).mean(axis=(2, 4)).reshape(len(d["X"]), -1)  # 32 x 32
    objs = sorted(np.unique(d["y"]), key=lambda s: int(s[3:]))
    return X, np.array([objs.index(s) for s in d["y"]])


def mnist_data():
    from sklearn.model_selection import train_test_split
    d = np.load("data/mnist_train.npz")
    X, _, y, _ = train_test_split(d["X"].astype(np.float64) / 255.0, d["y"], train_size=3000,
                                  stratify=d["y"], random_state=0)
    return X, y


def sklearn_data(name):
    from sklearn import datasets
    from sklearn.preprocessing import StandardScaler
    if name == "digits":
        X, y = datasets.load_digits(return_X_y=True); return X.astype(float), y
    if name == "wine":
        X, y = datasets.load_wine(return_X_y=True); return StandardScaler().fit_transform(X.astype(float)), y
    X, y = datasets.load_iris(return_X_y=True)          # features in cm; drop the exact duplicate
    _, first = np.unique(X, axis=0, return_index=True); first = np.sort(first)
    return X[first].astype(float), y[first]


def main(which):
    obj_names = [str(i + 1) for i in range(20)]
    if "rolls" in which:
        X, y = two_rolls(n_per=1000, a=1.0, H=20.0, seed=0)
        run(X, y, ["roll A", "roll B"], "rolls", point_size=5, extra=dict(dataset="two interleaved Swiss rolls"))
    if "rolls_ch15" in which:
        X, y = two_rolls(n_per=1000, a=1.0, H=20.0, seed=0)
        run(X, y, ["roll A", "roll B"], "rolls_ch15", c_h=1.5, point_size=5)
    if "coil20" in which:
        X, y = coil20_data()
        run(X, y, obj_names, "coil20", c_h=1.5, connect="bridge", point_size=6, extra=dict(dataset="COIL-20 32x32"))
        kamada_kawai("coil20", obj_names, 15)
    if "coil20_ch2" in which:
        X, y = coil20_data()
        run(X, y, obj_names, "coil20_ch2", c_h=2.0, connect="bridge", point_size=6)
    if "mnist" in which:
        X, y = mnist_data()
        run(X, y, [str(c) for c in range(10)], "mnist", point_size=3)
    for name, labels in [("digits", [str(c) for c in range(10)]), ("wine", ["class 0", "class 1", "class 2"]),
                         ("iris", ["setosa", "versicolor", "virginica"])]:
        if name in which:
            X, y = sklearn_data(name)
            run(X, y, labels, name, seeds=(0, 1, 2, 3, 4), point_size=4 if name == "digits" else 22)


if __name__ == "__main__":
    main(sys.argv[1:] or ["rolls", "rolls_ch15", "coil20", "coil20_ch2", "mnist", "digits", "wine", "iris"])
