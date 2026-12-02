# GDTML — Geodesic Diffusion Tensor for Machine Learning

Code to reproduce every result of the paper

> **Geodesic Diffusion Tensor for Estimation of the Local Riemannian Metric in Machine Learning**  
> Alexandre L. M. Levada — Computing Department, Federal University of São Carlos (UFSCar)

Geodesic Diffusion Tensor (GDT) estimates, at every sample of a point cloud, the local Riemannian metric
tensor, a basis of the tangent space and the local intrinsic dimension. At each sample $x_i$ it computes the
normalized second moment of a short random step $x_j - x_i$ whose probabilities

1. use **shortest-path distances on a $k$-nearest-neighbour graph** (truncated Dijkstra), so that steps follow
   the data instead of cutting across folds;
2. are corrected by an **$\alpha = 1$ density normalization**, so that densely sampled regions do not bias the
   estimate;
3. **exclude the point itself**; the second moment is divided by a known kernel constant $c_K h^2$, so that the
   tangent eigenvalues are close to 1 and the normal ones close to 0.

This repository extends the reproducibility package of the original (applied-mathematics) version of the paper, with the figures, checks and experiments added in the computer-science version: the illustrations of the algorithm, the reference implementation and the 30-line listing, the push-forward experiment (measuring the distortion of an embedding), and the study of how GDT reshapes $k$-nearest-neighbour graphs.

---

## Contents

### Estimators

| File | Description |
|---|---|
| `gdt.py` | Full estimator used in the main experiments: GDT and its variants (centred, $\alpha=0$, Euclidean or exact geodesic kernels, graph-smoothed bandwidths), local PCA baseline, error measures, dimension rule |
| `gdt_ref.py` | Compact reference implementation that follows the definition of the paper line by line; also computes the push-forward (cometric) of a feature map $F$. Used by the scripts added in the computer-science version |
| `listing1_gdt.py` | The 30-line implementation printed as Listing 1 of the paper |
| `manifolds.py` | Samplers of the synthetic manifolds, with exact tangent spaces |
| `theory.py` | Closed-form predictions of the bias expansion on the torus |
| `synth_data.py` | Two interleaved Swiss rolls (synthetic control of the graph experiments) |
| `graphs.py` | $k$-NN graph experiments: GDT edge lengths, spring and Kamada–Kawai layouts, metrics |

### Experiments and figures

| Script | What it does | Paper | Time* |
|---|---|---|---|
| `exp1_bias.py` | Bias expansion on $S^1$, $S^2$ (exact and graph distances) and on the torus | Q1: bias and torus figures | ~10 min |
| `exp2_density.py` | Density invariance: $\alpha=1$ vs $\alpha=0$ on $S^1$ and $S^2$ | Q2: both density figures | ~30 min |
| `exp3_swiss.py` | Geodesic vs Euclidean neighbourhoods on a tight Swiss roll | Q3: Swiss-roll curves and maps | ~10 min |
| `exp4_convergence.py` | Convergence rates and run time, $n$ from 1,000 to 32,000 | Q3: convergence figure | ~20 min |
| `exp5_noise_dim.py` | Noise in $\mathbb{R}^D$, run time versus $D$ | Q4: noise and run-time figure | ~15 min |
| `exp6_benchmark.py` | Benchmark on 8 manifolds, bandwidth sweep, metric error, intrinsic dimension | Q4: tangent-error table and numbers in the text | ~30 min |
| `exp7_real.py` | Image manifolds rendered from a photograph; tangent-distance classification of the digits | Q4 real data: image-manifold table, digits | ~20 min |
| `exp8_real_sweep.py` | Bandwidth sweep on the image manifolds (run after `exp7_real.py`) | Q4 real data: panels (a)–(b) of the real-data figure | ~20 min |
| `exp9_pushforward.py` | Linear chart of a square and orthographic chart of a spherical cap (3 seeds) | Q5: numbers in the text | ~3 min |
| `exp10_graphs.py` | Euclidean vs GDT-weighted $k$-NN graphs: two Swiss rolls, COIL-20, MNIST, digits, wine, iris | Graph section: figures and table | ~30 min |
| `exp11_graph_edge_stats.py` | Length-stratified AUC, the two stretching mechanisms on COIL-20, MNIST statistics | Graph section: numbers in the text | <1 min |
| `check_implementation.py` | Circle vs bias expansion; Listing 1 and `gdt.py` vs reference implementation; linear chart | Sections 3–4 | ~1 min |
| `fig_cs_illustrations.py` | Motivation, pipeline and push-forward figures | Introduction, Section 3, Q5 | ~3 min |
| `plots.py` | Figures of `exp1`–`exp8` from the saved results | Section 5 | <1 min |
| `fig_schematic.py` | Schematic figure of the original version of the paper (not used in this version) | — | <1 min |
| `make_tables.py` | LaTeX tables of `exp6` | Q4: tangent-error table | <1 min |
| `make_graph_table.py` | LaTeX rows of the summary table of the graph section | Graph section: summary table | <1 min |
| `download_data.py` | Downloads MNIST and COIL-20 into `data/` | Graph section | ~1 min |
| `run_graph_dataset.py` | Euclidean vs GDT $k$-NN graphs for any scikit-learn or OpenML dataset (`name`, `name:version` or `id=N`) | — (new datasets) | minutes |
| `run_all.sh` | Runs the whole pipeline | — | several hours |

\* On a 2-core machine with 8 GB of RAM. The graph experiments take most of their time in the spring layouts.

---

## 1. Installation

Requires Python ≥ 3.10. The results of the paper were obtained with Python 3.13, NumPy 2.5, SciPy 1.18,
scikit-learn 1.9, scikit-image 0.26, Matplotlib 3.11, NetworkX 3.7 and rdata 1.1.

```bash
git clone https://github.com/alexandrelevada/GDTML.git
cd GDTML
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Quick start

Using the compact implementation (`gdt_ref.py`):

```python
import numpy as np
from gdt_ref import gdt

rng = np.random.default_rng(0)
z = rng.uniform(-1, 1, 3000); phi = rng.uniform(0, 2 * np.pi, 3000); r = np.sqrt(1 - z ** 2)
X = np.c_[r * np.cos(phi), r * np.sin(phi), z]          # 3000 points on the unit sphere S^2

P = gdt(X, k=30, c_h=2.0, d=2)          # one 3 x 3 tensor per sample
print(np.median(np.linalg.eigvalsh(P), axis=0))   # ~[0.04, 0.88, 1.04]: one normal, two tangent directions

# metric of an embedding: displacements of a feature map F, weights computed on the data
F = X[:, :2]                            # orthographic chart (x, y)
P_F = gdt(X, k=30, c_h=2.0, d=2, F=F)   # cometric dF dF^T; its inverse is the metric in the chart
```

Main arguments of `gdt_ref.gdt(X, k, h=None, c_h, d, alpha=1.0, centred=False, F=None, geodesic=True)`:
`k` neighbours of the graph; bandwidth `h` (default `c_h * median r_k`); `d` is used only for the constant
$c_K = 1/(d+4)$ of the kernel $K(t)=(1-t)_+$; `alpha=0` disables the density normalization; `centred=True`
returns the covariance of the step (recommended for tangent spaces); `geodesic=False` uses Euclidean distances
(the GDT-E ablation). With `return_all=True` it also returns the transition probabilities, the degrees and $h$.

For the full set of variants and the local PCA baseline, use `gdt.gdt(X, d, k, h, ...)` (see the docstrings in
`gdt.py`; its output is a dictionary with the eigenvalues `eig` and the eigenvectors `U` of every tensor).

## 3. Reproducing the paper

All scripts must be run **from the repository root**. Results go to `results/` (JSON, NPZ and LaTeX), figures to
`figs/` (PDF and PNG), the rendered image manifolds to `cache/`, and downloaded data to `data/`.

### Step 1 — checks and illustrations (Sections 1–4)

```bash
mkdir -p results figs cache data
python check_implementation.py      # circle vs theory; Listing 1 == reference implementation
python fig_cs_illustrations.py      # figs/fig_motivation.pdf, figs/fig_pipeline.pdf, figs/fig_pushforward.pdf
```

### Step 2 — main experiments (Section 5, Q1–Q4)

```bash
python exp1_bias.py
python exp2_density.py
python exp3_swiss.py
python exp4_convergence.py
python exp5_noise_dim.py
python exp6_benchmark.py
python exp7_real.py
python exp8_real_sweep.py           # after exp7_real.py
python plots.py 1 2 3 4 5 7 8
python make_tables.py
```

### Step 3 — $k$-NN graph experiments

```bash
pip install rdata                   # only needed to read the COIL-20 file (already in requirements.txt)
python download_data.py             # MNIST and COIL-20 -> data/
python exp10_graphs.py              # all datasets; or e.g. python exp10_graphs.py rolls coil20
python exp11_graph_edge_stats.py
python make_graph_table.py
```

### Step 4 — measuring the distortion of an embedding (Q5)

```bash
python exp9_pushforward.py
```

### Everything at once

```bash
bash run_all.sh
```

### Where each result of the paper comes from

| Paper element | Output | Produced by |
|---|---|---|
| Fig. "Why we need local rulers" | `figs/fig_motivation.pdf` | `fig_cs_illustrations.py motivation` |
| Fig. "The stages of GDT" | drawn with TikZ in the LaTeX source | — |
| Fig. "GDT on a folded spiral" | `figs/fig_pipeline.pdf` | `fig_cs_illustrations.py pipeline` |
| Listing 1 | `listing1_gdt.py` | checked by `check_implementation.py` |
| Proof idea on the circle (numbers) | `results/check_implementation.json` | `check_implementation.py` |
| Q1: bias on $S^1$, $S^2$; torus blocks | `figs/fig_bias_curves.pdf`, `figs/fig_torus_blocks.pdf` | `exp1_bias.py`, `plots.py 1` |
| Q2: density invariance ($S^1$, $S^2$) | `figs/fig_density.pdf`, `figs/fig_density_sphere.pdf` | `exp2_density.py`, `plots.py 2` |
| Q3: tight Swiss roll (curves and maps) | `figs/fig_swiss_curves.pdf`, `figs/fig_swiss_maps.pdf` | `exp3_swiss.py`, `plots.py 3` |
| Q3: convergence and run time | `figs/fig_convergence.pdf` | `exp4_convergence.py`, `plots.py 4` |
| Q4: tangent-error table | `results/tables_exp6_tangent.tex` | `exp6_benchmark.py`, `make_tables.py` |
| Q4: intrinsic dimension, bandwidth sweep, metric error | `results/tables_exp6_{dimension,bandwidth,tensor}.tex` | `exp6_benchmark.py`, `make_tables.py` |
| Q4: noise, ambient dimension, cost | `figs/fig_noise_runtime.pdf` | `exp5_noise_dim.py`, `plots.py 5` |
| Q4 real data: image-manifold table, digits | `results/exp7.json` (printed by the script) | `exp7_real.py` |
| Q4 real data: tangents shown as images | `figs/fig_image_tangents.pdf` | `exp7_real.py`, `plots.py 8` |
| Q4 real data: bandwidth sweep and digits accuracy | `figs/fig_real.pdf` | `exp7_real.py`, `exp8_real_sweep.py`, `plots.py 7` |
| Graph section: summary table | `results/graphs/table_graph_summary.tex` | `exp10_graphs.py`, `exp11_graph_edge_stats.py`, `make_graph_table.py` |
| Graph section: two Swiss rolls | `figs/fig_rolls_spring.pdf` (and `fig_rolls_edges.pdf`) | `exp10_graphs.py rolls` |
| Graph section: COIL-20 layouts and edge lengths | `figs/fig_coil20_kk.pdf`, `figs/fig_coil20_edges.pdf` | `exp10_graphs.py coil20` |
| Graph section: ablations quoted in the text | `results/graphs/results_{rolls_ch15,coil20_ch2}.json` | `exp10_graphs.py rolls_ch15 coil20_ch2` |
| Graph section: stratified AUC, COIL-20 mechanisms, MNIST | `results/graphs/edge_stats.json` | `exp11_graph_edge_stats.py` |
| Q5: linear chart and spherical cap | `results/exp9_pushforward.json`, `figs/fig_pushforward.pdf` | `exp9_pushforward.py`, `fig_cs_illustrations.py pushforward` |

The spring layouts of MNIST, digits, wine and iris (`figs/fig_{mnist,digits,wine,iris}_spring.pdf`) and the
spring layout of COIL-20 are also produced; they are discussed but not shown in the paper.

## 4. Running GDT on your own datasets

`run_graph_dataset.py` builds and compares the Euclidean and GDT-weighted $k$-NN graphs of any classification
dataset from scikit-learn (`iris`, `wine`, `breast-cancer`, `digits`) or from [OpenML](https://www.openml.org),
with the protocol of the graph section of the paper. Append `:VERSION` to choose an OpenML version, or use
`id=NUMBER` to give the OpenML id:

```bash
python run_graph_dataset.py iris
python run_graph_dataset.py breast-cancer --kk          # also Kamada-Kawai layouts
python run_graph_dataset.py vehicle                     # OpenML, active version
python run_graph_dataset.py cardiotocography:2          # OpenML, version 2
python run_graph_dataset.py id=1466 --c-h 1.5           # OpenML id
python run_graph_dataset.py adult --target class --drop-categorical --max-samples 2000
```

| Option | Default | Meaning |
|---|---|---|
| `--target COL` | dataset default | target column of an OpenML dataset |
| `--k`, `--k-max` | 15, 40 | $k$ is increased from `--k` until the graph is connected; beyond `--k-max` the components are joined by their shortest edges |
| `--c-h` | 2.0 | bandwidth $h = c_h\,\mathrm{median}_i\, r_k(x_i)$ (use 1–1.5 on strongly curved data) |
| `--eps` | 0.1 | regularization of the local metric $M_i = (\widehat P_i + \varepsilon I)^{-1}$ |
| `--seeds` | 3 | layout initializations |
| `--max-samples` | 3000 | stratified subsample of larger datasets |
| `--no-scale` | off | keep the original feature scales (default: standardize) |
| `--drop-categorical` | off | ignore categorical columns instead of one-hot encoding them |
| `--similarity` | `median` | edge weights $\exp(-L^2/\sigma^2)$ with $\sigma$ = median length, or `selftune`: $\exp(-L^2/(\sigma_i\sigma_j))$ with $\sigma_i$ = 7th shortest edge at vertex $i$ |
| `--layout` | `spring` | `spring` (Fruchterman–Reingold), `fa2` (ForceAtlas2, LinLog mode) or `kk` (Kamada–Kawai, lengths as distances) |
| `--init` | `random` | initial positions: seeded random, or `mds` (classical MDS of the shortest-path distances) |
| `--zoom P` | off | show only the [P, 100−P] percentile range of the coordinates (display only) |
| `--iterations` | 300 | iterations of the spring and ForceAtlas2 layouts |
| `--kk` | off | also draw Kamada–Kawai layouts with the settings of the paper |
| `--name` | from the dataset | prefix of the output files |

Preprocessing: missing values are imputed with the median, constant columns and exact duplicate rows are removed,
and samples with no graph neighbour within the kernel radius (where GDT is undefined) are dropped; every step is
reported. The script prints a summary (AUC and length-stratified AUC of inter-class edges, inter-class weight,
spectral ARI, layout silhouette and 5-NN accuracy, median stretching factors) and saves the figures in `figs/` and
the results in `results/graphs/`. OpenML downloads are cached by scikit-learn in `~/scikit_learn_data`.

Two practical remarks: after standardization, one-hot columns create large jumps between categories and can split
the graph by category (hence `--drop-categorical`); and the spring layout costs $O(n^2)$ per iteration, so keep
`--max-samples` at a few thousand.

**When most vertices collapse into a small region of the figure.** With the default weights, edges two or three
times longer than the median get weights $e^{-4}$ to $e^{-9}$; peripheral vertices attached only by such edges are
pushed far away by the repulsion of the layout, and the rescaling of the coordinates squeezes everything else.
`--similarity selftune` keeps every vertex attached to its own neighbours and is usually the most effective fix;
`--layout fa2 --init mds` emphasizes clusters, and `--zoom 1` crops the view. For example:

```bash
python run_graph_dataset.py breast-cancer --similarity selftune
python run_graph_dataset.py breast-cancer --similarity selftune --layout fa2 --init mds --zoom 1
python run_graph_dataset.py breast-cancer --layout kk --init mds
```

The defaults reproduce the protocol of the paper. `--similarity` changes the inter-class weight and the spectral
ARI (not the AUCs), so numbers obtained with `selftune` are not directly comparable with those of the paper; the
layout options change only the layout metrics.

## 5. Data

| Dataset | Source | Preprocessing |
|---|---|---|
| Synthetic manifolds | generated (`manifolds.py`, `synth_data.py`) | — |
| `camera` photograph | distributed with scikit-image | rotated / rescaled, $32\times 32$, disk mask (`exp7_real.py`) |
| Digits, wine, iris | distributed with scikit-learn | wine standardized; iris: one exact duplicate removed, features in cm |
| MNIST | original IDX files, public mirror [fgnt/mnist](https://github.com/fgnt/mnist) | stratified sample of 3000 training images (`random_state=0`), pixels in $[0,1]$ |
| COIL-20 (Nene, Nayar & Murase, 1996) | processed version shipped with the R package [AccelBenchmark](https://github.com/bhtang127/AccelBenchmark) | $4\times 4$ block averages ($32\times 32$, $D=1024$) |

`download_data.py` checks the size of both downloaded datasets and the MNIST label counts.

## 6. Notes on reproducibility

- All random number generators are seeded, so repeated runs give the same numbers; timings depend on the machine.
  The force-directed (spring) layouts are the one exception that can differ in the last digit across platforms:
  their 300 iterations amplify floating-point rounding, so the layout silhouette and 5-NN accuracy may change by
  about 0.1 (well within their standard deviation across initializations).
- Two different implementations are provided on purpose. `gdt.py` is the full estimator used in `exp1`–`exp8`;
  `gdt_ref.py` follows the definition of the paper line by line and is used by the scripts added in this version.
  With the same graph and bandwidth they return the same tensors to machine precision, and so does Listing 1
  (`check_implementation.py` verifies both).
- `gdt_ref.py` never forms the $D \times D$ tensor when only edge lengths are needed: `graphs.py` applies
  $(\widehat P_i + \varepsilon I)^{-1}$ through the singular value decomposition of $Z_i$, which keeps the
  experiments with $D = 1024$ (COIL-20) and $D = 784$ (MNIST) cheap in memory.
- GDT is undefined at a sample with no graph neighbour within the kernel radius $h$ (zero degree). The scripts
  stop with an explicit message in that case; increase $c_h$ or remove isolated outliers.
- In the graph experiments, $k = 15$ is increased until the graph is connected, except on COIL-20, whose objects
  are genuinely separate manifolds: there the three components of the $k = 15$ graph are joined by their two
  shortest edges, and $c_h = 1.5$ is used so that the GDT neighbourhoods remain local (see the paper).
- The real-data scripts of the main experiments store the rendered image manifolds in `cache/` (about 0.5 GB).

## 7. Practical recommendations

- Use the **uncentred** tensor when the metric (diffusion) tensor itself is needed and the **centred** one to
  estimate tangent spaces.
- Choose $k$ large enough to keep the graph distortion small ($k \approx 20$–$40$) and
  $h = c_h\,\mathrm{median}_i\, r_k(x_i)$ with $c_h \in [1, 3]$, using the smaller values on strongly curved data.
  A median tangent eigenvalue far from 1 indicates that $h$ is too large or $k$ too small.
- Graph geodesics are sensitive to noise in high ambient dimension: denoise the data, or use the Euclidean
  kernel, when $D\sigma^2$ is comparable to the squared graph resolution.

## 8. Citation

```bibtex
@article{levada_gdtml,
  author = {Levada, Alexandre L. M.},
  title  = {Geodesic Diffusion Tensor for Estimation of the Local Riemannian Metric in Machine Learning},
  year   = {2026},
  note   = {https://arxiv.org/abs/2612.02345}
}
```

## 9. License

MIT License (see `LICENSE`).

## Contact

Alexandre L. M. Levada — alexandre.levada@ufscar.br
