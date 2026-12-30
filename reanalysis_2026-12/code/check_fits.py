# Fit-setting diagnostics: run Locat on a fixed gene subset under a fitting configuration; save per-gene fits
# usage: TAGV=<tag> [WGMM_* env] python check_fits.py <dataset> [n_genes]
import os, sys, time, zlib
name = sys.argv[1]
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 400
TAG = os.environ.get("TAGV", "run")
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np, pandas as pd
import rerun
from rerun import build, reset_seeds
import wgmm_patch
wgmm_patch.apply(os.environ.get("WGMM_VARIANT", "V3"))
import fastpatch; fastpatch.apply()
if os.environ.get("NULL_ROBUST") == "1":
    import nullpatch; nullpatch.apply()
from locat.locat import LOCAT
import locat.locat as L

def key_of(w):
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    return (zlib.crc32(np.flatnonzero(w > 0).astype(np.int64).tobytes()), zlib.crc32(np.round(w, 12).tobytes()))

FITS = {}
_orig_signal = L.LOCAT.signal_gmm
def signal_capture(self, weights, n_comp=None):
    g = _orig_signal(self, weights, n_comp)
    FITS[key_of(weights)] = (g, wgmm_patch.LAST_ITERS[0])
    return g
L.LOCAT.signal_gmm = signal_capture

a, emb, kw_init, regcov, extra = build(name)
freq = (a.X > 0).mean(0)
elig = np.flatnonzero((freq > 0) & (freq <= 0.9))
genes = list(a.var_names[np.sort(np.random.default_rng(7).choice(elig, size=min(NG, len(elig)), replace=False))])
reset_seeds()
t0 = time.time()
m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
if regcov: m._reg_covar = 1e-6
tf = lambda x: np.clip(np.asarray(x), 0.0, np.inf)
res = m.gmm_scan(weights_transform=tf, rc_lambda_values=np.linspace(1.0, 2.0, 8), include_depletion_scan=True, genes=genes, **extra)
t1 = time.time()
null = m._null_distribution
names = list(a.var_names)
rows, params = [], {}
for g, r in res.items():
    gp = m.get_gene_prior(names.index(g), tf)
    fit, iters = FITS.get(key_of(gp), (None, None))
    e = gp > 0
    ll = float(np.sum(gp[e] * np.log(np.clip(fit.pdf(m._embedding[e]), 1e-300, None))) / gp[e].sum()) if fit is not None else np.nan
    p1 = r.sample_size / a.n_obs
    rows.append(dict(gene=g, sample_size=r.sample_size, K=r.K_components, iters=iters, loglik=ll,
                     zscore=r.zscore, raw_conc=r.zscore * float(null.std(p1)) + float(null.mean(p1)),
                     concentration_pval=r.concentration_pval, depletion_pval_crossfit=r.depletion_scan.get("crossfit_p"),
                     cf_ratio_l1=r.depletion_scan.get("cf_ratio_l1"), h_sens=r.h_sens, pval_published_rule=r.pval))
    if fit is not None: params[g] = dict(pis=np.asarray(fit.pis), mus=np.asarray(fit.mus), sigmas=np.asarray(fit.sigmas))
os.makedirs("out/fitdiag", exist_ok=True)
pd.DataFrame(rows).to_csv(f"out/fitdiag/{name}_{TAG}.csv", index=False)
pd.to_pickle(params, f"out/fitdiag/{name}_{TAG}_params.pkl")
it = pd.DataFrame(rows).iters
print(f"{name} {TAG}: {len(rows)} genes in {t1-t0:.1f}s | EM iters median {it.median():.0f}, at cap: {(it>=wgmm_patch.MAXIT).mean():.2%}", flush=True)
