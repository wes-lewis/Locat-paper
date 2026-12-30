# Stable Locat configuration on a benchmark input: exact speedups + expressing-cells-only EM, diagonal covariance,
# 3 independently converging starts, cross-fitted depletion; parallel setup and gene scan
# usage: python bench_stable.py <dataset>
import os, sys, time
os.environ.setdefault("WGMM_COV", "diag"); os.environ.setdefault("WGMM_NINITS", "3"); os.environ.setdefault("FIX_RIK", "1")
import numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
import rerun
import fastpatch; fastpatch.apply()
import wgmm_patch; wgmm_patch.apply("V3")
import parscan; parscan.enable_jax_cache()
import setuppar; setuppar.apply()
import locat.locat as L
from locat.locat import LOCAT

if __name__ == "__main__":
    name = sys.argv[1]
    OUT = Path(f"out/bench/{name}")
    a = sc.read_h5ad(OUT / "input.h5ad")
    a.X = a.X.toarray().astype(np.float64)
    rerun.reset_seeds(13)
    tt = time.time()
    m = LOCAT(adata=a, cell_embedding=a.obsm["X_pca"].astype(np.float64)[:, :8], k=20, show_progress=False,
              knn=a.obsp["connectivities"], knn_mode="connectivity")
    m._reg_covar = 1e-6
    m.background_pdf(weights_transform=L.clip_weights)
    t_setup = time.time() - tt
    tt = time.time()
    res = parscan.parallel_gmm_scan(m, None, dict(weights_transform=L.clip_weights, max_freq=0.9, include_depletion_scan=True,
                                                  rc_lambda_values=np.linspace(1.0, 2.0, 8)),
                                    n_workers=int(os.environ.get("SCAN_WORKERS", 16)), threads=1)
    t_scan = time.time() - tt
    rows = []
    for g, r in res.items():
        s = r.depletion_scan; c = s["count_mode"]
        rows.append(dict(gene=g, sample_size=r.sample_size, concentration_pval=r.concentration_pval, zscore=r.zscore, K=r.K_components,
                         depletion_pval_count=L._safe_p(c["p_value"]), depletion_pval_crossfit=s.get("crossfit_p"),
                         cf_ratio_l1=s.get("cf_ratio_l1"), cf_ratio_l1p5=s.get("cf_ratio_l1.5"), h_sens=r.h_sens,
                         pval_published_rule=r.pval, p0_count=c.get("p0_abs"), obs_count=c.get("obs_prop")))
    pd.DataFrame(rows).to_csv(OUT / "locat_stable.csv", index=False)
    print(f"{name} locat_stable: setup {t_setup:.1f}s, scan {t_scan:.1f}s, total {(t_setup + t_scan)/60:.1f} min for {len(rows)} genes", flush=True)
