# CS 580 · Single-source personalized PageRank

Dhruv Mehta, Harsh Jain, Yash Yeole · University of Illinois Chicago · December 2026

Read **CS580_SSPPR_Reviewed.pdf** for the implementation, results and conclusions. This is the Option (iii) reproduction of Wei, Wen and Yang, ICDT 2024, DOI 10.4230/LIPIcs.ICDT.2024.9.

## Package

- `ssppr.py` implements graph preparation, the three-phase query driver, the power-series reference and the baseline interfaces.
- `kernels.cpp` implements budgeted Backward Push, forward propagation, independent random walks, the adaptive search and per-trial residual corrections.
- `datasets.py` reads and canonicalizes the four real inputs and generates the synthetic families. Raw files are included in `data/`. SHA256SUMS covers the distributed input bytes.
- `experiments.py` runs E1 through E5 and writes one JSON file per real source and tolerance, one per synthetic instance and a separate file containing the 2,000-trial candidate estimates.
- `analyze.py` generates the four PNG figures and summary.json. The standalone CS580_SSPPR_Reviewed.tex embeds the figures and tables for the submitted measurements.
- `validate.py` checks small graphs against an independent direct linear solve and an analytic star solution.

## Reproduce on Linux

Use Python 3.12, a C++17 compiler, and the packages below. PDF regeneration additionally needs pdfLaTeX with pgfplots, amsfonts, lmodern, geometry, booktabs, fancyhdr, hyperref and graphicx. Start from the extracted folder.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
g++ -std=c++17 -O3 -shared -fPIC kernels.cpp -o kernels.so
sha256sum -c SHA256SUMS
python validate.py
python analyze.py
pdflatex CS580_SSPPR_Reviewed.tex
~~~

The delivered JSON is sufficient to regenerate the plots and report. To repeat the measurements from scratch, move the supplied measurement folder aside first. The runner resumes by skipping completed query files. It never uses a stored answer to generate a new estimate.

~~~sh
mv measurements measurements_original
mkdir measurements
export OPENBLAS_NUM_THREADS=1
python datasets.py
for graph in facebook dblp youtube stanford
do
  python experiments.py "$graph" --sources 30 --eps .01 .001 .0001
done
for graph in directed regular star
do
  python experiments.py "$graph" --eps .001 .0001
done
pdflatex CS580_SSPPR_Reviewed.tex
~~~

For a smaller smoke run in an empty measurements directory, use `python experiments.py facebook --sources 1 --eps .01`. Run from the project directory. Optional `--offset` starts at a later index in the same 30-source panel. Elapsed times vary by machine, graph caching, background load and compiler. Standard-library RNG distribution implementations can differ across toolchains.

## Reading the JSON

Each real-query record gives the source, graph size, epsilon, seeds, candidate count, phase lengths, max absolute error, candidate misses, wall time and measured work. The adaptive operation count equals the sum of phase1_steps, trial_push_edges, final_push_edges, residue_lookups and phase3_steps. Uniform uses the same counters. The `power` and `forward` records contain actual operation counts and runtime. `mc_walk_count` is the analytical required sample count; the `mc` record is present only for executed Monte Carlo runs. `bound_scale` is the per-source quantity from Theorem 10 or 12, before unspecified constants or logarithmic factors. A ratio to that quantity is descriptive.

Dense source IDs are reconstructed by sorting the original observed integer labels. Edge counts in JSON are stored arcs after preprocessing. Undirected inputs use both traversal directions. For the synthetic directed family, the generator parameter is the number of requested edges divided by n, before sink repair. In E2, each row of values is one independent trial conditional on the fixed candidate/push state and columns follow the candidates list. Grouped median analyses discard a final incomplete batch.

Input provenance: Facebook Page–Page from the MUSAE edge file (also mirrored in PacktPublishing/Graph-Data-Modeling-in-Python, CH02/data/musae_facebook_edges.csv). DBLP and YouTube from SNAP bigdata/communities. Stanford from SNAP web-Stanford. The loader lists source URLs; the report cites the dataset pages.

## Complementary study

The supplied three-graph Numba study is preserved separately in supplement/Three_graph_study.zip. Appendix D uses its archived results. The main source and experiments above concern the four-graph implementation.

## GitHub repository

https://github.com/Harshjain5903/cs580-ssppr
