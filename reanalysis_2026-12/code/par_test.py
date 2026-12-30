# Check parallel scan reproduces sequential scan exactly, and time it
# usage: WGMM_COV=diag WGMM_NINITS=3 python par_test.py <dataset> [n_genes]
import os, sys, time
name = sys.argv[1]; NG = int(sys.argv[2]) if len(sys.argv) > 2 else 600
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np, pandas as pd
import rerun
from rerun import build, reset_seeds
import fastpatch; fastpatch.apply()
import wgmm_patch; wgmm_patch.apply("V3")
import parscan; parscan.enable_jax_cache()
from locat.locat import LOCAT

if __name__ == "__main__":
    a, emb, kw_init, regcov, extra = build(name)
    freq = (a.X > 0).mean(0)
    elig = np.flatnonzero((freq > 0) & (freq <= 0.9))
    genes = list(a.var_names[np.sort(np.random.default_rng(7).choice(elig, size=min(NG, len(elig)), replace=False))])
    import locat.locat as L
    tf = L.clip_weights  # Locat's own default transform (picklable, unlike a lambda)
    reset_seeds()
    t0 = time.time()
    m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
    if regcov: m._reg_covar = 1e-6
    m.background_pdf(weights_transform=tf)
    t_setup = time.time() - t0
    scan_kw = dict(weights_transform=tf, rc_lambda_values=np.linspace(1.0, 2.0, 8), include_depletion_scan=True, **extra)
    cols = lambda res: pd.DataFrame({g: dict(z=r.zscore, pc=r.concentration_pval, pd=r.depletion_pval, p=r.pval, hs=r.h_sens,
                                             cf=r.depletion_scan.get("crossfit_p"), cfr=r.depletion_scan.get("cf_ratio_l1"))
                                     for g, r in res.items()}).T
    if os.environ.get("SKIP_SEQ") == "1":
        seq = None; t_seq = float(os.environ.get("SEQ_TIME", "nan"))
    else:
        t = time.time(); seq = cols(m.gmm_scan(genes=genes, **scan_kw)); t_seq = time.time() - t
    print(f"{name}: setup {t_setup:.1f}s | sequential scan {t_seq:.1f}s", flush=True)
    for nw in [int(x) for x in os.environ.get("NWORKERS", "4,8,16").split(",")]:
        t = time.time(); par = cols(parscan.parallel_gmm_scan(m, genes, scan_kw, n_workers=nw, threads=1)); tp = time.time() - t
        same = None if seq is None else par.shape == seq.shape and all(np.allclose(par[c].astype(float), seq[c].astype(float), rtol=1e-10, atol=0, equal_nan=True) for c in seq.columns)
        print(f"  {nw:2d} workers: {tp:.1f}s ({t_seq/tp:.1f}x vs sequential) | identical to sequential: {same}", flush=True)
