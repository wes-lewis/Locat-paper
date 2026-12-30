# Locat reanalysis after the NARGAB review (December 2026)

NAR Genomics and Bioinformatics (manuscript NARGAB-2026-311) rejected the
preprint (bioRxiv 10.64898/2026.04.03.716370, v3) with an invitation to
resubmit. Both reviewers and the editor raised the same core issues with the
inference. This folder holds the code and results from testing those issues
and the proposed fixes.

All analyses used locat 0.1.5 (identical to KlugerLab/Locat `main` for the
parts examined) and the preprocessing in this repo's figure notebooks. Runs
were done on a 24-core Linux machine.

## Datasets

| Name | Source | Cells |
|---|---|---|
| PBMC3k | `data/pbmc3k_processed.h5ad` | 2,638 |
| Kang control / stimulated | `data/kang_counts_25k.h5ad` (GSE96583) | 12,315 / 12,358 |
| Murine dermis (E14.5 control) | GEO GSE255534, GSM8074015, subset to `data/E145_dermal_erez_2026/*_metadata.csv` | 5,572 |

## What was found

### 1. The final calls are made by the penalty terms, not the tests
In the published results, a rule using only the penalty terms (h_sens and
h_size) reproduces every dermis call and 97-98% of Kang calls. The depletion
test is significant for 88-99% of genes, so it hardly separates anything.
(`results/01_saved_results_iut`)

### 2. The depletion expectation double-counts density
The expected share of expressing cells in the depletion region is computed by
weighting cells by background density. Cell positions already sample that
density, so this weights dense regions twice. The plain share of cells in
the region is the correct null expectation. (`results/02_main_reruns`)

### 3. The depletion test is miscalibrated through selection bias
On permuted genes (no spatial structure) on the real PBMC3k embedding, the
share of genes rejected at p<0.05 (5% expected):

| Depletion test | Rejected at p<0.05 |
|---|---|
| Published (density-weighted) | 97% |
| Cell-share expectation, any overdispersion 0-0.05 | 35-82% |
| Cell share + cross-fitting | 3.5% (0.6% at p<0.01) |

The cause is that each gene's own fitted density defines the region it is
then tested on. Cross-fitting (fit on half the cells, test on the other half,
swap, Bonferroni) fixes it with a plain binomial and no overdispersion,
effective-sample-size scaling or trial cap. (`results/04_calibration`)

### 4. Run-to-run and seed variability
- The seeds passed in the notebooks have no effect: Locat resets its random
  state inside `LOCAT()` and `gmm_scan()`, and the JAX fit seed is fixed at 1.
  Table S4 therefore measures repeat runs with identical settings, not seeds.
- Repeat runs are usually bit-identical, but Kang stimulated sometimes lands on
  a different solution (call-set Jaccard 0.78). (`results/03_reproducibility`)
- With seeds actually controlling the fits, per-gene results vary
  substantially (concentration z rank correlation about 0.5-0.7 between
  seeds). Competing fits differ clearly in likelihood, so this is EM landing
  in different local optima, not a flat objective. Diagonal covariance with
  three independently converging starts raised per-gene stability to 0.88-0.98.
  (`results/06_fit_diagnostics`)
- Locat's multi-start EM loop stops all starts as soon as one converges; the
  fixed version lets each start converge on its own.

### 5. Runtime
Kang stimulated, 6,750 genes:

| Version | Full run |
|---|---|
| Locat 0.1.5 | 18.6 min |
| + nearest-neighbour helpers (identical output) | 6.5 min |
| + EM on expressing cells only, weighted stopping, deterministic k-means++ | 2.4 min |
| Stable configuration (diagonal, 3 starts), parallel setup and scan, 16 workers | about 3.1 min |

The setup previously built cells x cells distance matrices (quadratic time
and memory); a k-d tree gives identical results. The parallel gene scan gives
identical results and a 10x faster scan with 16 workers. (`results/07_speed`)

### 6. Benchmark
Mean cell-type specificity of the top 50 genes (stable revised Locat: q<0.05,
cross-fitted ratio <=0.7, ranked by h_sens):

| Dataset | Locat, stable revised | Locat, today | Best other method |
|---|---|---|---|
| PBMC3k | 0.577 | 0.578 | SpectralRH 0.558 |
| Kang control | 0.744 | 0.732 | GSPA 0.611 |
| Kang stimulated | 0.727 | 0.709 | GSPA 0.536 |
| Dermis | 0.814 | 0.896 | LMD 0.745 |

Revised Locat calls no low-specificity genes in any dataset, while other
methods rank housekeeping genes (GAPDH, SRGN, CYBA) highly. In dermis, it
misses 35 broad fibroblast genes covering a quarter to half of the cells
(cross-fitted ratio 0.71-0.87); whether those count as localized is a
definitional choice for the paper. (`results/08_benchmark`,
`figures/08_benchmark`)

## Open decisions
- The effect-size cutoff (cross-fitted ratio): call counts at 0.5-0.8 are in
  `results/08_benchmark/stable_call_counts.csv`.
- Whether setup fits (background, null curve) need three starts; setup is now
  the slowest part on larger datasets.

## Layout
- `REPRODUCE.md`: which commands produced each results folder, and the two
  switches in `rerun.py` that reproduce earlier runs exactly.
- `setup_workspace.sh`: recreates the working directory, data and environments.
- `envs/`: package versions for each environment, the LMD build change, the
  repo commits used, and the machine.
- `code/`: every script as run. Most expect a working directory containing
  `Locat-paper/` and, for the patched runs, the patch modules alongside.
  The method changes are also in wes-lewis/Locat, branch `reeval-2026-12`, as
  package modules with tests.
- `results/NN_*`: outputs by analysis, numbered as above.
- `results/logs/`: run logs with progress bars removed.
- `figures/`: figures by analysis.

Not included (large, regenerable): h5ad inputs, per-threshold depletion
pickles, fitted-parameter pickles.
