# Benchmark driver: rebuild benchmark inputs as in Locat-paper scripts, run one method, save scores
# usage: python bench.py <dataset> <method>   method in: input locat hotspot haystack gini wilcoxon spectralrh
import os, sys, time
os.environ.setdefault("FIX_RIK", "1")  # benchmark uses corrected pseudogene filter
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path
# scanpy 1.11.5 calls getnnz on sparse arrays; convert to csr_matrix first
import scanpy.neighbors._common as _nc
_orig_sc = _nc._ind_dist_shortcut
_nc._ind_dist_shortcut = lambda d: _orig_sc(sp.csr_matrix(d))

name, method = sys.argv[1], sys.argv[2]
OUT = Path(f"out/bench/{name}"); OUT.mkdir(parents=True, exist_ok=True)
INP = OUT / "input.h5ad"
CT = {"pbmc3k": "louvain", "kang_ctrl": "cell_type", "kang_stim": "cell_type", "dermis": "celltype"}[name]
R = "Locat-paper/"

def build_input():
    if name == "pbmc3k":  # raw-from-processed, min_cells=20, <90% expressed (benchmark notes)
        p = sc.read_h5ad(R + "data/pbmc3k_processed.h5ad")
        a = p.raw.to_adata()
        frac = np.asarray((a.X > 0).mean(0)).ravel(); ncell = np.asarray((a.X > 0).sum(0)).ravel()
        a = a[:, (ncell >= 20) & (frac < 0.9)].copy()
        a.obs = p.obs.copy()
        for k in p.obsm: a.obsm[k] = p.obsm[k].copy()
        for k in p.obsp: a.obsp[k] = p.obsp[k].copy()
        a.uns = p.uns.copy()
    elif name.startswith("kang"):  # run_kang_real_dataset.py
        raw = sc.read_h5ad(R + "data/kang_counts_25k.h5ad")
        a = raw[raw.obs["label"] == name.split("_")[1]].copy()
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
        e = np.asarray((a.X > 0).sum(0)).ravel()
        a = a[:, e >= 100].copy()
        sc.pp.pca(a, n_comps=50); sc.pp.neighbors(a, n_neighbors=20, n_pcs=50)
    elif name == "dermis":  # dc_adata_proc: notebook 1 pipeline (Rik filter fixed) + its neighbors
        from rerun import build
        a, *_ = build("dermis")
        a.X = sp.csr_matrix(a.X)
        sc.pp.neighbors(a, n_neighbors=15, n_pcs=30)
    a.obs[CT] = pd.Categorical(a.obs[CT].astype(str))
    a.X = sp.csr_matrix(a.X, dtype=np.float32)
    keep_obs = [CT] + [c for c in ["label"] if c in a.obs]
    a.obs = a.obs[keep_obs]
    a.raw = None
    a.layers.clear()
    a.write_h5ad(INP)
    print(name, a.shape, "cell types:", a.obs[CT].nunique(), flush=True)

t0 = time.time()
if method == "input":
    build_input(); sys.exit()

a = sc.read_h5ad(INP)
X = a.X.toarray().astype(np.float64)

if method == "locat":
    import rerun  # applies the two-mode depletion patch
    from locat.locat import LOCAT
    import locat.locat as L
    a.X = X
    rerun.reset_seeds(13)
    m = LOCAT(adata=a, cell_embedding=a.obsm["X_pca"].astype(np.float64)[:, :8], k=20, show_progress=True,
              knn=a.obsp["connectivities"], knn_mode="connectivity")
    m._reg_covar = 1e-6
    res = m.gmm_scan(weights_transform=lambda x: np.clip(np.asarray(x), 0.0, np.inf), max_freq=0.9,
                     include_depletion_scan=True, rc_lambda_values=np.linspace(1.0, 2.0, 8))
    rows = []
    for g, r in res.items():
        s = r.depletion_scan; c = s["count_mode"]
        rows.append(dict(gene=g, sample_size=r.sample_size, concentration_pval=r.concentration_pval,
                         depletion_pval_density=r.depletion_pval, depletion_pval_count=L._safe_p(c["p_value"]), depletion_pval_crossfit=s.get("crossfit_p"),
                         h_size=r.h_size, h_sens=r.h_sens, pval_published_rule=r.pval, K=r.K_components, zscore=r.zscore,
                         cf_ratio_l1=s.get("cf_ratio_l1"), cf_ratio_l1p5=s.get("cf_ratio_l1.5"), cf_expected_frac_l1=s.get("cf_expected_frac_l1"),
                         p0_count=c.get("p0_abs"), obs_count=c.get("obs_prop")))
    pd.DataFrame(rows).to_csv(OUT / "locat.csv", index=False)

elif method == "hotspot":
    import hotspot as hs_pkg
    a.X = sp.csr_matrix(X)
    hs = hs_pkg.Hotspot(a, layer_key=None, model="normal", latent_obsm_key="X_pca", umi_counts_obs_key=None)
    hs.create_knn_graph(weighted_graph=False, n_neighbors=30)
    hs.compute_autocorrelations()
    hs.results[["FDR"]].rename(columns={"FDR": "score"}).to_csv(OUT / "hotspot.csv")  # ascending

elif method == "haystack":
    import singleCellHaystack as sch
    res = sch.haystack(a, coord="pca")
    res.result.set_index("gene")[["logpval"]].rename(columns={"logpval": "score"}).to_csv(OUT / "haystack.csv")  # ascending

elif method == "gini":
    from giniclust3.gini import giniIndex
    gg, _ = giniIndex(X.T)
    pd.DataFrame({"score": -np.asarray(gg)}, index=a.var_names).to_csv(OUT / "gini.csv")  # negated: ascending

elif method == "wilcoxon":
    b = a.copy()
    if "X_pca" not in b.obsm: sc.pp.pca(b, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(b, n_neighbors=30, n_pcs=min(50, b.obsm["X_pca"].shape[1]))
    sc.tl.leiden(b, resolution=0.5, key_added="ld")
    sc.tl.rank_genes_groups(b, groupby="ld", method="wilcoxon", use_raw=False, pts=False)
    rg = b.uns["rank_genes_groups"]; best = {}
    for grp in rg["names"].dtype.names:
        for g, p in zip(rg["names"][grp], rg["pvals_adj"][grp]):
            if g not in best or p < best[g]: best[g] = p
    pd.DataFrame({"score": pd.Series(best)}).to_csv(OUT / "wilcoxon.csv")  # ascending

elif method == "spectralrh":
    sys.path.insert(0, "locat-0.1")
    from locat.spectralrh import build_size_nulls, size_matched_pvalues, score_genes_with_graph_metrics
    b = a.copy()
    sc.pp.pca(b, n_comps=50); sc.pp.neighbors(b, n_neighbors=20, n_pcs=50)
    s = score_genes_with_graph_metrics(b, use_connectivities=True, normalized_laplacian=True, m_eigs=96)
    bank = build_size_nulls(b, W_key="connectivities", layer=None, normalized_laplacian=True, m_eigs=96, P=256, seed=42)
    sz = size_matched_pvalues(s, bank, two_sided=False)
    sz["score"] = sz[["p_entropy_sizeNull", "pct_rayleigh_sizeNull"]].mean(axis=1)
    sz[["score"]].to_csv(OUT / "spectralrh.csv")  # ascending
else:
    raise ValueError(method)
print(f"{name} {method} done in {(time.time()-t0)/60:.1f} min", flush=True)
