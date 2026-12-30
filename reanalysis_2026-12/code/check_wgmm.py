# Run Locat on a fixed random gene subset under a wgmm variant; record per-gene results and timing
# usage: python check_wgmm.py <dataset> <V0|V1|V2|V3> [n_genes]
import os, sys, time
name, variant = sys.argv[1], sys.argv[2]
NG = int(sys.argv[3]) if len(sys.argv) > 3 else 300
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np, pandas as pd
import rerun
from rerun import build, reset_seeds
import wgmm_patch
wgmm_patch.apply(variant)
from locat.locat import LOCAT
import locat.locat as L

a, emb, kw_init, regcov, extra = build(name)
freq = (a.X > 0).mean(0)
elig = np.flatnonzero((freq > 0) & (freq <= 0.9))
genes = list(a.var_names[np.sort(np.random.default_rng(7).choice(elig, size=min(NG, len(elig)), replace=False))])
reset_seeds()
t0 = time.time()
m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
if regcov: m._reg_covar = 1e-6
t_setup0 = time.time()
res = m.gmm_scan(weights_transform=lambda x: np.clip(np.asarray(x), 0.0, np.inf), rc_lambda_values=np.linspace(1.0, 2.0, 8),
                 include_depletion_scan=True, genes=genes, **extra)
t1 = time.time()
rows = [dict(gene=g, sample_size=r.sample_size, concentration_pval=r.concentration_pval, zscore=r.zscore,
             depletion_pval_count=L._safe_p(r.depletion_scan["count_mode"]["p_value"]),
             depletion_pval_crossfit=r.depletion_scan.get("crossfit_p"), h_sens=r.h_sens,
             pval_published_rule=r.pval, K=r.K_components, p1=r.sample_size / a.n_obs) for g, r in res.items()]
null = m._null_distribution
for r in rows:
    r["null_mu"] = float(null.mean(r["p1"])); r["null_sd"] = float(null.std(r["p1"])); r["raw_conc"] = r["zscore"] * r["null_sd"] + r["null_mu"]
os.makedirs("out/wgmm_check", exist_ok=True)
pd.DataFrame(rows).to_csv(f"out/wgmm_check/{name}_{variant}{os.environ.get('TAGV', '')}.csv", index=False)
null = m._null_distribution
print(f"{name} {variant}: {len(rows)} genes, total {t1-t0:.1f}s (init {t_setup0-t0:.1f}s, scan incl. null+background {t1-t_setup0:.1f}s)", flush=True)
