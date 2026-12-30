# Rerun Locat v0.1.5 per Locat-paper notebooks, computing depletion with both beta0 definitions
# usage: python rerun.py {pbmc3k|kang_ctrl|kang_stim|dermis}
import sys, re, time, inspect, random, os
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.sparse as sp
import locat.locat as L
from locat.locat import LOCAT

SEED = int(os.environ.get("LOCAT_SEED", 13))
FIX_RIK = os.environ.get("FIX_RIK", "0") == "1"
TAG = os.environ.get("TAG", "")
R = "Locat-paper/"
OUT = "out"

def reset_seeds(seed=SEED):
    random.seed(seed); np.random.seed(seed); return seed

# patch depletion_pval_scan: same code, beta0 switchable to plain cell fraction
_MODE = ["density"]
src = inspect.getsource(L.LOCAT.depletion_pval_scan)
src = "\n".join(l[4:] for l in src.splitlines())  # dedent method
old = "w0 = f0_x / float(np.sum(f0_x))"
assert old in src, "beta0 line not found"
src = src.replace(old, "w0 = (np.full_like(f0_x, 1.0 / f0_x.size) if _MODE[0] == 'count' else f0_x / float(np.sum(f0_x)))")
ns = dict(vars(L)); ns["_MODE"] = _MODE
exec(src, ns)
_dps = ns["depletion_pval_scan"]

from scipy.stats import binom as _binom
from scipy.special import logsumexp as _lse
_CF_RNG = [None]
_CF_LAST = [{}]

def crossfit_depletion(self, gmm1, gene_prior, lambda_values, min_p0=0.10, min_expected=3, min_deficit=0.04, eps_rel=0.01):
    # fit gene density on one half of cells, test depletion on the other half; Bonferroni over the two folds
    import zlib
    X = self._embedding; n = X.shape[0]
    f0 = np.clip(self._background_gmm.pdf(X), 1e-300, np.inf)
    expr = np.asarray(gene_prior) > 0
    # split depends only on the seed and this gene's expressing cells, so results do not depend on gene order;
    # CF_SPLIT=sequential reproduces the earlier runs, which drew splits from one stream in gene order
    if os.environ.get("CF_SPLIT", "per_gene") == "sequential":
        if _CF_RNG[0] is None: _CF_RNG[0] = np.random.default_rng(SEED + 1000)
        rng = _CF_RNG[0]
    else:
        rng = np.random.default_rng([SEED + 1000, zlib.crc32(np.flatnonzero(expr).astype(np.int64).tobytes())])
    fold = rng.random(n) < 0.5
    ps = []
    eff = {1.0: [0, 0, 0.0], 1.5: [0, 0, 0.0]}  # lambda -> [k in region, expressing test cells, expected count]
    for fitmask in (fold, ~fold):
        test = ~fitmask
        gp = np.where(fitmask, gene_prior, 0.0)
        nfit = int((gp > 0).sum()); E = expr & test; nE = int(E.sum())
        if nfit < 5 or nE < 5: ps.append(1.0); continue
        g = self.fit_wgmm(max(1, min(gmm1.n_comp, nfit // 5)), weights=gp)
        fA = np.clip(g.pdf(X), 1e-300, np.inf)
        for lam_e in eff:  # held-out effect size at fixed contrasts, no admissibility filter
            reg_e = f0 > lam_e * fA
            eff[lam_e][0] += int((reg_e & E).sum()); eff[lam_e][1] += nE; eff[lam_e][2] += nE * float(reg_e[test].mean())
        best, m = None, 0
        for lam in lambda_values:
            reg = f0 > lam * fA
            p0 = float(reg[test].mean()); k = int((reg & E).sum()); obs = k / nE
            if p0 < min_p0 or nE * p0 < min_expected or (p0 - obs) < min_deficit or obs > (p0 / lam) * (1 - eps_rel):
                continue
            m += 1
            lp = _lse([_binom.logcdf(k - 1, nE, p0), _binom.logpmf(k, nE, p0) + np.log(0.5)])
            best = lp if best is None or lp < best else best
        if m == 0: ps.append(1.0); continue
        p = float(np.exp(best)); p = -np.expm1(m * np.log1p(-p)) if m > 1 else p
        ps.append(min(max(p, 1e-300), 1.0))
    _CF_LAST[0] = {f"cf_ratio_l{lam_e:g}": (k / ex if ex > 0 else np.nan) for lam_e, (k, ne, ex) in eff.items()}
    _CF_LAST[0].update({f"cf_expected_frac_l{lam_e:g}": (ex / ne if ne > 0 else np.nan) for lam_e, (k, ne, ex) in eff.items()})
    return float(min(1.0, 2 * min(ps)))

def dps_both(self, *a, **k):
    _MODE[0] = "density"; res = _dps(self, *a, **k)
    if os.environ.get("CROSSFIT", "1") == "1":  # CROSSFIT=0 reproduces the first-round reruns (no cross-fit)
        _CF_LAST[0] = {}
        res["crossfit_p"] = crossfit_depletion(self, a[0], a[1], k.get("lambda_values"))
        res.update(_CF_LAST[0])
    _MODE[0] = "count"; alt = _dps(self, *a, **k)
    _MODE[0] = "density"
    res["count_mode"] = {kk: alt.get(kk) for kk in ["p_value", "best_lambda", "p0_abs", "obs_prop", "tested"]}
    res["count_mode"]["per_lambda"] = alt.get("per_lambda")
    return res
L.LOCAT.depletion_pval_scan = dps_both

PSEUDO = re.compile("|".join(f"(?:{p})" for p in [r"^Gm\d+", r"Rik$", r"^AC\d+", r"^AA\d+", r"^A[0-9]{6,}",
                                                    r"^Mir\d+", r"^Rpl\d*-\d+", r"^Rps\d*-\d+", r"^Linc"]))
def drop_pseudo(a):
    m = pd.Index(a.var_names.astype(str)).to_series().str.contains(PSEUDO).values if FIX_RIK else pd.Index(a.var_names.astype(str)).to_series().str.match(PSEUDO).values
    return a[:, ~m].copy()

def keep_1pct(a, X):
    n = np.asarray((X > 0).sum(axis=0)).ravel() if sp.issparse(X) else (X > 0).sum(axis=0)
    return a[:, (n / a.n_obs) > 0.01].copy()

def lognorm_layer(a):
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=1e4, layer="counts")
    sc.pp.log1p(a, layer="counts")
    a.X = a.layers["counts"].copy()
    a.raw = a.copy()
    return a

def dense64(a):
    a.X = np.asarray(a.X.todense() if sp.issparse(a.X) else a.X, dtype=np.float64)
    return a

def build(name):
    if name.endswith("_perm"):  # null: permute each gene's expression across cells, embedding fixed
        a, emb, kw, rc, ex = build(name[:-5])
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(a.n_vars, size=min(2000, a.n_vars), replace=False))
        a = a[:, idx].copy()
        a.X = np.column_stack([rng.permutation(a.X[:, j]) for j in range(a.n_vars)])
        a.var_names = [f"perm_{g}" for g in a.var_names]
        return a, emb, kw, rc, ex
    reset_seeds()
    if name == "pbmc3k":  # FigS1_3kPBMC/pbmc_locat_PCA_locat01_repro.ipynb
        p = sc.read_h5ad(R + "data/pbmc3k_processed.h5ad")
        a = drop_pseudo(p.raw.to_adata())
        a = keep_1pct(a, a.X)
        a.obs = p.obs.copy(); a.uns = p.uns.copy()
        for k in p.obsm: a.obsm[k] = p.obsm[k].copy()
        for k in p.obsp: a.obsp[k] = p.obsp[k].copy()
        emb = a.obsm["X_pca"].astype(np.float64)[:, :8]
        kw_init = dict(knn=a.obsp.get("connectivities"), knn_mode="connectivity")
        return dense64(a), emb, kw_init, True, dict(max_freq=0.9)
    if name.startswith("kang"):  # Perturb_PBMC/Perturb_PBMC_newlocpval_021826_locat01_repro.ipynb
        a = sc.read_h5ad(R + "data/kang_counts_25k.h5ad")
        a = lognorm_layer(a)
        a = drop_pseudo(a)
        a = keep_1pct(a, a.layers["counts"])
        lab = name.split("_")[1]
        s = a[a.obs["label"] == lab].copy()
        sc.pp.highly_variable_genes(s, n_top_genes=4000, flavor="cell_ranger", subset=False, layer="counts")
        sc.pp.pca(s)
        emb = s.obsm["X_pca"].astype(np.float64)[:, :5]
        extra = dict(max_freq=0.9) if lab == "stim" else {}
        return dense64(s), emb, {}, False, extra
    if name == "dermis":  # Fig2_Dermal_Condensate/DermalC_pca_save_adata_1_repro.ipynb + runlocat_2
        d = "data/dermis/GSM8074015_E14.5CTL_"
        g = sc.read_10x_mtx  # not used; files are prefixed
        from scipy.io import mmread
        M = sp.csr_matrix(mmread(d + "matrix.mtx.gz")).T.tocsr()
        bc = pd.read_csv(d + "barcodes.tsv.gz", header=None, sep="\t")[0].astype(str)
        ft = pd.read_csv(d + "features.tsv.gz", header=None, sep="\t")
        a = ad.AnnData(X=M.astype(np.float32), var=pd.DataFrame(index=ft[1].astype(str).values))
        a.obs_names = ("E14CTL_" + bc).values
        a.var_names_make_unique()
        meta = pd.read_csv(R + "data/E145_dermal_erez_2026/E14.5_wls_dermal_CTL_metadata.csv", index_col=0)
        common = meta.index.intersection(a.obs_names)
        print("dermis cells matched:", len(common), "of", len(meta))
        a = a[common].copy(); a.obs = meta.loc[common].copy()
        a = lognorm_layer(a)
        a = drop_pseudo(a)
        a = keep_1pct(a, a.layers["counts"])
        sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=4000, layer=None, subset=False)
        reset_seeds()
        sc.pp.pca(a, n_comps=50, use_highly_variable=True, svd_solver="arpack")
        emb = a.obsm["X_pca"].astype(np.float64)[:, :5]
        return dense64(a), emb, {}, True, dict(rc_n_trials_cap=int(np.sqrt(a.shape[0])), rc_min_expected=3,
                                               rc_n_eff_scale=0.6, rc_weight_mode="binary", max_freq=0.9)
    raise ValueError(name)

def main(name):
    pass

if __name__ == "__main__":
  name = sys.argv[1]
  t0 = time.time()
  a, emb, kw_init, regcov, extra = build(name)
  print(name, a.shape, emb.shape, flush=True)
  reset_seeds()
  m = LOCAT(a, emb, 20, show_progress=True, n_bootstrap_inits=50, **kw_init)
  if regcov: m._reg_covar = 1e-6
  w_transform = lambda x: np.clip(np.asarray(x), 0.0, np.inf)
  res = m.gmm_scan(weights_transform=w_transform, rc_lambda_values=np.linspace(1.0, 2.0, 8),
                   include_depletion_scan=True, **extra)
  rows = []
  for gname, r in res.items():
      s = r.depletion_scan; c = s["count_mode"]
      rows.append(dict(gene=gname, sample_size=r.sample_size, concentration_pval=r.concentration_pval,
                       depletion_pval_density=r.depletion_pval, depletion_pval_count=L._safe_p(c["p_value"]), depletion_pval_crossfit=s.get("crossfit_p"),
                       h_size=r.h_size, h_sens=r.h_sens, pval_published_rule=r.pval,
                       best_lambda_density=s.get("best_lambda"), p0_density=s.get("p0_abs"), obs_density=s.get("obs_prop"),
                       best_lambda_count=c.get("best_lambda"), p0_count=c.get("p0_abs"), obs_count=c.get("obs_prop"),
                       # beta0 both ways at lambda=1 for direct comparison
                       p0_density_l1=(s["per_lambda"][0]["p0_abs"] if s.get("per_lambda") else np.nan),
                       p0_count_l1=(c["per_lambda"][0]["p0_abs"] if c.get("per_lambda") else np.nan)))
  df = pd.DataFrame(rows)
  df.to_csv(f"{OUT}/rerun_{name}{TAG}.csv", index=False)
  pd.to_pickle({g: dict(density=r.depletion_scan.get("per_lambda"), count=r.depletion_scan["count_mode"].get("per_lambda"),
                       n_trials=r.depletion_scan.get("n_trials_eff"), sidak=r.depletion_scan.get("sidak_penalty"))
                 for g, r in res.items()}, f"{OUT}/perlambda_{name}{TAG}.pkl")
  print(f"{name}{TAG} seed={SEED} fix_rik={FIX_RIK} done: {len(df)} genes in {(time.time()-t0)/60:.1f} min", flush=True)
