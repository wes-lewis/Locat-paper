# Cell-type specificity (tau) of top-K genes under published vs revised Locat rankings, PBMC3k
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.stats import false_discovery_control

_p = sc.read_h5ad("Locat-paper/data/pbmc3k_processed.h5ad"); a = _p.raw.to_adata(); a.obs = _p.obs.copy()
if "louvain" not in a.obs:
    a.obs["louvain"] = sc.read_h5ad("Locat-paper/data/pbmc3k_processed.h5ad").obs["louvain"].reindex(a.obs_names)
print("lognorm data", a.shape, "louvain NA:", int(a.obs.louvain.isna().sum()))
X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
cts = a.obs["louvain"].astype("category").cat.categories
M = np.vstack([X[(a.obs["louvain"] == c).values].mean(0) for c in cts])
rs = M.sum(0)
tau = pd.Series(np.where(rs > 0, M.max(0) / np.where(rs > 0, rs, 1), np.nan), index=a.var_names)

d = pd.read_csv("out/rerun_pbmc3k.csv").set_index("gene")
d["p_iut"] = np.maximum(d.concentration_pval, d.depletion_pval_count)
d["q"] = false_discovery_control(d.p_iut.values)
d["dep_ratio"] = (d.obs_count / d.p0_count).fillna(1.0)  # observed/expected share in depletion region, lower = more depleted

def rank(by):
    return d.sort_values(by, kind="mergesort").index.tolist()

R = {
    "published (final p, penalized)": rank(["pval_published_rule"]),
    "revised: IUT p, ties in file order": rank(["p_iut"]),
    "revised: IUT p, ties by h_sens": rank(["p_iut", "h_sens"]),
    "revised: IUT p, ties by depletion ratio": rank(["p_iut", "dep_ratio"]),
    "revised: q<0.05 first, then by depletion ratio": d.assign(nc=(d.q >= 0.05)).sort_values(["nc", "dep_ratio"], kind="mergesort").index.tolist(),
    "revised: q<0.05 first, then by h_sens": d.assign(nc=(d.q >= 0.05)).sort_values(["nc", "h_sens"], kind="mergesort").index.tolist(),
    "concentration p only": rank(["concentration_pval"]),
}
rows = []
for n, r in R.items():
    v = [g for g in r if g in tau.index and not np.isnan(tau[g])]
    rows.append({"ranking": n, **{f"tau@{k}": round(float(np.mean([tau[g] for g in v[:k]])), 3) for k in (100, 200, 400)},
                 **{f"frac>0.5@{k}": round(float(np.mean([tau[g] > 0.5 for g in v[:k]])), 2) for k in (100, 400)}})
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv("out/tau_rankings_pbmc3k.csv", index=False)
