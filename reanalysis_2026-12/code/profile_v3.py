# Profile current Locat (no patches) on a gene subset: where does the time go?
# usage: python profile_locat.py <dataset> [n_genes]
import os, sys, time, cProfile, pstats, io
name = sys.argv[1]; NG = int(sys.argv[2]) if len(sys.argv) > 2 else 400
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np
from rerun import build, reset_seeds  # rerun patches the depletion scan; reload Locat below to undo

# use the unpatched depletion scan so this profiles today's Locat
import importlib
orig_src = importlib.reload(importlib.import_module("locat.locat"))
import fastpatch; fastpatch.apply()
import wgmm_patch; wgmm_patch.apply("V3")
from locat.locat import LOCAT

a, emb, kw_init, regcov, extra = build(name)
freq = (a.X > 0).mean(0)
elig = np.flatnonzero((freq > 0) & (freq <= 0.9))
genes = list(a.var_names[np.sort(np.random.default_rng(7).choice(elig, size=min(NG, len(elig)), replace=False))])
reset_seeds()
pr = cProfile.Profile()
t0 = time.time(); pr.enable()
m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
if regcov: m._reg_covar = 1e-6
t1 = time.time()
f0 = m.background_pdf(weights_transform=lambda x: np.clip(np.asarray(x), 0.0, np.inf))  # background + null curve
t2 = time.time()
res = m.gmm_scan(weights_transform=lambda x: np.clip(np.asarray(x), 0.0, np.inf), rc_lambda_values=np.linspace(1.0, 2.0, 8),
                 include_depletion_scan=True, genes=genes, **extra)
t3 = time.time(); pr.disable()
print(f"{name} {a.shape} {NG} genes | init {t1-t0:.1f}s | background+null {t2-t1:.1f}s | gene scan {t3-t2:.1f}s ({(t3-t2)/len(res)*1000:.0f} ms/gene) "
      f"| projected full scan {(t3-t2)/len(res)*len(elig)/60:.1f} min for {len(elig)} genes")
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45); print(s.getvalue())
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(20); print(s.getvalue())
