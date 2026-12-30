# Reproducing the reanalysis

Everything runs from one workspace directory (on the original machine, `~/locat_reeval`) containing the
scripts from `code/`, `Locat-paper/` and `locat-0.1/` at the commits in `envs/repo_commits.txt`, and the
dermis files under `data/dermis/`. `setup_workspace.sh` recreates this layout and the environments. Outputs
are written to `out/` and were copied into `results/` and `figures/` here.

Environments (`envs/`):

| Name | Used for | Versions |
|---|---|---|
| `.venv` | Locat reruns and diagnostics | `venv_requirements.txt` (locat 0.1.5, scanpy 1.11.5, jax 0.6.2 CPU) |
| `.venv_methods` | benchmark inputs, Hotspot, Haystack, GiniClust, Wilcoxon, SpectralRH, Locat on benchmark inputs | `venv_methods_requirements.txt` (scipy <1.17, scikit-learn <1.7 pinned) |
| `.venv_gspa` | GSPA | `venv_gspa_requirements.txt` |
| micromamba `lmd` | LMD (R) | `lmd_conda_env.yml`, `lmd_R_sessionInfo.txt`, `lmd_source_patch.txt` |
| `.venv_gpu` | GPU timing test only | `venv_gpu_requirements.txt` |

Machine: `envs/machine.txt` (24 cores, 93 GB RAM). Timings depend on load; several were taken with other jobs
running, as noted in the logs.

Two environment switches in `rerun.py` reproduce earlier runs exactly (checked on PBMC3k: all genes
identical):
- `CROSSFIT=0`: no cross-fitted test. The first-round reruns were made before it existed; the extra fits
  consume NumPy's global random state and shift later genes' fits.
- `CF_SPLIT=sequential`: cross-fit halves drawn from one random stream in gene order, as in the runs before the
  parallel work. The default (`per_gene`) seeds each gene's split from its own expressing cells.

`FIX_RIK=1` applies the corrected pseudogene filter (dermis only). `TAG` names outputs; `LOCAT_SEED` was used
for repeat runs (it does not change Locat's own random state; see README).

## Commands by results folder

### 01_saved_results_iut
    .venv: python iut_saved.py

### 02_main_reruns
    .venv: CROSSFIT=0 python rerun.py {pbmc3k|kang_ctrl|kang_stim|dermis}        -> rerun_<d>.csv
           python summarize.py pbmc3k kang_ctrl kang_stim dermis                 -> summary_grid_long.csv, reproduction_check.csv
           python plot_genes.py <d> 6                                           -> genes_*.csv, figures/02_main_reruns
           python tau_rankings.py; python tau_all.py pbmc3k kang_ctrl kang_stim dermis
           CF_SPLIT=sequential TAG=_cf python rerun.py {pbmc3k|kang_ctrl|kang_stim}
           CF_SPLIT=sequential FIX_RIK=1 TAG=_cf python rerun.py dermis          -> rerun_<d>_cf.csv

### 03_reproducibility
    .venv: CROSSFIT=0 LOCAT_SEED=14 TAG=_s14 python rerun.py {kang_stim|kang_ctrl}
           CROSSFIT=0 LOCAT_SEED=13 TAG=_s13b python rerun.py kang_stim
           CROSSFIT=0 TAG=_pl python rerun.py pbmc3k                              (also saves per-threshold scans)
The Kang stimulated first-round run landed on a different solution from the later repeats with identical
settings; which solution a run lands on was not controllable (see README, section 4).

### 04_calibration
    .venv: CROSSFIT=0 python rerun.py pbmc3k_perm; python rho_sweep.py pbmc3k_pl pbmc3k_perm
           CF_SPLIT=sequential TAG=_cf python rerun.py pbmc3k_perm

### 05_effect_size_cutoffs
    .venv: python cutoffs.py {pbmc3k|kang_ctrl|kang_stim|dermis}                  (reads rerun_<d>_cf.csv)

### 06_fit_diagnostics
    .venv: wgmm_check.sh <d>, seed_check.sh <d>   -> wgmm_check/*.csv without "_fix" (SUPERSEDED: early patch
                                                     made the 10 background fits identical)
           seed_check2.sh <d>                      -> wgmm_check/*_fix*.csv; python compare_seeds.py pbmc3k
           fitgrid.sh pbmc3k 400; moreseeds.sh pbmc3k -> fitdiag/; python analyze_fitgrid.py pbmc3k; python bestof.py pbmc3k 8
           stab.sh <d>                             -> fitdiag/*fastv3*, *diag_ms3*; python stab_analyze.py pbmc3k dermis
`wgmm_check/pbmc3k_V3_fix_n5_*` used the multi-start loop before it was fixed (all starts stopped when one
converged) and are superseded by the `diag_ms3` runs.

### 07_speed
    .venv: python test_fastpatch.py kang_stim
           python speed_compare.py <d> orig|fast 300; speed_steps.sh kang_stim
           WGMM_COV=diag WGMM_NINITS=3 python speed_compare.py <d> fast_v3_stable 300
           WGMM_COV=diag WGMM_NINITS=3 python par_test.py kang_stim 600|100000
           WGMM_COV=diag WGMM_NINITS=3 python setup_test.py kang_stim; python setup_timing.py kang_stim
`partest_kang_full.log` records 8 workers before per-worker thread limits (3.0x); the 8/16/22-worker timings
after the fix are in the README (7.8x/10.0x/9.0x) and were run with `SKIP_SEQ=1 SEQ_TIME=705.7`.

### 08_benchmark
    .venv_methods: python bench.py <d> input
                   bench_queue.sh <d>                              (GiniClust, Wilcoxon, Hotspot, Haystack, SpectralRH)
    .venv_gspa:    python bench_ext.py <d> gspa                    (reads input_X.npz/input_genes.csv exported from input.h5ad)
    lmd env:       lmd_queue.sh                                    (python bench_ext.py <d> lmd)
    .venv_methods: CF_SPLIT=sequential python bench.py <d> locat   -> scores/<d>/locat.csv (Locat today + cross-fit columns)
                   run_stable_bench.sh                             -> scores/<d>/locat_stable.csv, eval_stable.py outputs
                   python eval_bench.py ...; python eval_effects.py pbmc3k kang_stim dermis

## Not included
h5ad inputs (`out/bench/<d>/input.h5ad`, rebuilt by `bench.py <d> input`), per-threshold depletion pickles
(`perlambda_*.pkl`, rebuilt by `rerun.py`), fitted-parameter pickles (`fitdiag/*_params.pkl`), and JAX caches.
