# End-to-end timing and output equality: unmodified Locat vs Locat with exact speed patches
# usage: python speed_compare.py <dataset> <orig|fast> [n_genes]   (run each mode in its own process)
import os, sys, time
name, mode = sys.argv[1], sys.argv[2]
NG = int(sys.argv[3]) if len(sys.argv) > 3 else 300
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np, pandas as pd, importlib
from rerun import build, reset_seeds
importlib.reload(importlib.import_module("locat.locat"))  # undo rerun's depletion patch: profile today's code
import locat.locat as L
if "fast" in mode:
    import fastpatch; fastpatch.apply()
if "v3" in mode:
    import wgmm_patch; wgmm_patch.apply("V3")
if "null" in mode:
    import nullpatch; nullpatch.apply()
from locat.locat import LOCAT
a, emb, kw_init, regcov, extra = build(name)
freq = (a.X > 0).mean(0)
elig = np.flatnonzero((freq > 0) & (freq <= 0.9))
genes = list(a.var_names[np.sort(np.random.default_rng(7).choice(elig, size=min(NG, len(elig)), replace=False))])
tf = lambda x: np.clip(np.asarray(x), 0.0, np.inf)
reset_seeds()
t0 = time.time()
m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
if regcov: m._reg_covar = 1e-6
m.background_pdf(weights_transform=tf)
t1 = time.time()
res = m.gmm_scan(weights_transform=tf, rc_lambda_values=np.linspace(1.0, 2.0, 8), include_depletion_scan=False, genes=genes, **extra)
t2 = time.time()
df = pd.DataFrame({g: r._asdict() for g, r in res.items()}).T[["zscore", "concentration_pval", "depletion_pval", "pval", "K_components"]]
os.makedirs("out/speed", exist_ok=True); df.to_csv(f"out/speed/{name}_{mode}.csv")
per_gene = (t2 - t1) / len(res)
print(f"{name} {mode}: setup {t1-t0:.1f}s | scan {t2-t1:.1f}s for {len(res)} genes ({per_gene*1000:.0f} ms/gene) | "
      f"projected full run {(t1-t0 + per_gene*len(elig))/60:.1f} min for {len(elig)} genes", flush=True)
