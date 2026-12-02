#!/usr/bin/env bash
# Reproduces every experiment, figure and table of the paper (several hours on a laptop).
# Run from the repository root.
set -e
mkdir -p results figs cache data

# Sections 1-4: implementation checks and illustrations
python check_implementation.py      # circle vs theory; Listing 1 and gdt.py vs gdt_ref.py
python fig_cs_illustrations.py      # fig_motivation, fig_pipeline, fig_pushforward

# Section 5, Q1-Q4: main experiments
python exp1_bias.py                 # bias expansion: circle, sphere, torus
python exp2_density.py              # density invariance
python exp3_swiss.py                # geodesic vs Euclidean neighbourhoods
python exp4_convergence.py          # convergence rates, run time
python exp5_noise_dim.py            # noise, ambient dimension, run time
python exp6_benchmark.py            # tangent-error table, bandwidth / metric / dimension results
python exp7_real.py                 # image manifolds, digits (tangent distance)
python exp8_real_sweep.py           # bandwidth sweep on the image manifolds
python plots.py 1 2 3 4 5 7 8
python make_tables.py

# k-NN graph experiments
python download_data.py             # MNIST and COIL-20
python exp10_graphs.py              # two Swiss rolls, COIL-20, MNIST, digits, wine, iris (+ ablations)
python exp11_graph_edge_stats.py    # stratified AUC, COIL-20 mechanisms, MNIST statistics
python make_graph_table.py          # summary table of the graph section

# Q5: measuring the distortion of an embedding
python exp9_pushforward.py
