"""LaTeX summary table of the k-NN graph section (Table "Euclidean (E) versus GDT-weighted (G) k-NN graphs").
Reads results/graphs/results_<prefix>.json and results/graphs/edge_stats.json; writes
results/graphs/table_graph_summary.tex (rows only; the caption and header are in the paper)."""
import json

R = "results/graphs/"
st = json.load(open(R + "edge_stats.json"))
rows = [("Two Swiss rolls", "rolls", 3), ("COIL-20$^{\\dagger}$", "coil20", 1024), ("Digits", "digits", 64),
        ("MNIST", "mnist", 784), ("Wine", "wine", 13), ("Iris", "iris", 4)]
z = lambda v: 0.0 if abs(v) < 5e-4 else v          # print -0.000 as .000
f2 = lambda a, b, fmt: f"{z(a):{fmt}} $\\to$ {z(b):{fmt}}".replace("0.", ".")
lines = []
for name, p, D in rows:
    r = json.load(open(R + f"results_{p}.json")); E, G = r["euclid"], r["gdt"]; s = st[p]
    lines.append(" & ".join([name, str(r["n"]), str(D), str(r["k"]), str(r["d_hat"]), f"{r['m']:.0f}",
                             f"{100 * r['n_inter'] / r['n_edges']:.1f}",
                             f2(E["AUC"], G["AUC"], ".3f"), f2(s["strat_auc_E"], s["strat_auc_G"], ".2f"),
                             f"{E['share']:.1f} $\\to$ {G['share']:.1f}", f2(E["ARI"][0], G["ARI"][0], ".3f"),
                             f"{E['knn_acc'][0]:.1f} $\\to$ {G['knn_acc'][0]:.1f}"]) + "\\\\")
open(R + "table_graph_summary.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
