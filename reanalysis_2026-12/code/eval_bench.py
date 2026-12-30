# Benchmark evaluation: cell-type specificity S of top-K genes per method, plus disagreement candidates
# usage: python eval_bench.py pbmc3k kang_ctrl kang_stim dermis
import sys, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path
from scipy.stats import false_discovery_control as bh

CT = {"pbmc3k": "louvain", "kang_ctrl": "cell_type", "kang_stim": "cell_type", "dermis": "celltype"}
PCT = {"pbmc3k": 0.05, "dermis": 0.05, "kang_ctrl": 0.0, "kang_stim": 0.0}  # as in plot_real_dataset_comparison.py
KS = [50, 100, 200]
OTHERS = ["gspa", "lmd", "hotspot", "haystack", "spectralrh", "gini", "wilcoxon"]

def S_score(a, ct, pct_thresh):
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    lab = a.obs[ct].astype(str).values; cts = sorted(set(lab))
    M = np.vstack([X[lab == c].mean(0) for c in cts]); rs = M.sum(0); pct = (X > 0).mean(0)
    return pd.Series(np.where((rs > 0) & (pct >= pct_thresh), M.max(0) / np.where(rs > 0, rs, 1), np.nan), index=a.var_names), len(cts)

def locat_rankings(d):
    d = d.set_index("gene").copy()
    d["p_iut_cf"] = np.maximum(d.concentration_pval, d.depletion_pval_crossfit)
    d["q_cf"] = bh(d.p_iut_cf.values)
    d["dep_ratio"] = (d.obs_count / d.p0_count).fillna(1.0)
    d["called"] = (d.q_cf < 0.05) & (d.dep_ratio <= 0.5)
    nc = (~d.called).astype(int)
    ncq = (d.q_cf >= 0.05).astype(int)
    return d, {
        "Locat (revised q only, by ratio)": d.assign(nc=ncq).sort_values(["nc", "dep_ratio", "p_iut_cf"], kind="mergesort").index.tolist(),
        "Locat (published)": d.sort_values("pval_published_rule", kind="mergesort").index.tolist(),
        "Locat (revised, depletion ratio)": d.assign(nc=nc).sort_values(["nc", "dep_ratio", "p_iut_cf"], kind="mergesort").index.tolist(),
        "Locat (revised, h_sens)": d.assign(nc=nc).sort_values(["nc", "h_sens", "p_iut_cf"], kind="mergesort").index.tolist(),
    }

rows, cand = [], []
for name in sys.argv[1:]:
    B = Path(f"out/bench/{name}")
    a = sc.read_h5ad(B / "input.h5ad")
    S, K = S_score(a, CT[name], PCT[name])
    d, R = locat_rankings(pd.read_csv(B / "locat.csv"))
    for m in OTHERS:
        f = B / f"{m}.csv"
        if f.exists():
            s = pd.read_csv(f, index_col=0)["score"]
            R[m] = s.sort_values(kind="mergesort").index.tolist()
    valid = S.dropna()
    for meth, r in R.items():
        v = [g for g in r if g in valid.index]
        for k in KS:
            x = valid[v[:k]].values
            rows.append(dict(dataset=name, n_celltypes=K, method=meth, k=k, mean_S=x.mean(), ci95=1.96 * x.std(ddof=1) / np.sqrt(len(x)),
                             all_genes_median_S=float(valid.median())))
    # percentile rank of each gene in each method (100 = top)
    pr = {}
    for meth, r in R.items():
        r = [g for g in r if g in d.index]
        pr[meth] = pd.Series(100 * (1 - np.arange(len(r)) / len(r)), index=r)
    P = pd.DataFrame(pr)
    oth = [m for m in OTHERS if m in P]
    P["others_median_pct"] = P[oth].median(axis=1)
    P["others_n_top100"] = sum((P[m] >= 100 * (1 - 100 / len(P))) for m in oth)
    P["S"] = S.reindex(P.index)
    P["locat_revised_called"] = d.called.reindex(P.index).fillna(False).astype(bool)
    P["locat_published_called"] = d.pval_published_rule.reindex(P.index) < 0.05
    P["q_cf"] = d.q_cf.reindex(P.index)
    P["n_expr"] = d.sample_size.reindex(P.index)
    P["dataset"] = name
    hiS = P.S >= P.S.quantile(0.9)
    loS = P.S <= P.S.quantile(0.25)
    P["case"] = ""
    P.loc[P.locat_revised_called & hiS & (P.others_median_pct < 50), "case"] = "locat_win: called, high S, others rank low"
    P.loc[~P.locat_revised_called & hiS & (P.others_n_top100 >= 3), "case"] = "locat_miss: not called, high S, >=3 others top-100"
    P.loc[P.locat_revised_called & loS, "case"] = "locat_questionable: called, low S"
    P.loc[~P.locat_revised_called & loS & (P.others_n_top100 >= 3), "case"] = "others_questionable: >=3 others top-100, low S, Locat not called"
    cand.append(P[P.case != ""].reset_index().rename(columns={"index": "gene"}))
    print(name, "cases:", P.case.value_counts().to_dict(), flush=True)

t = pd.DataFrame(rows)
t.to_csv("out/bench_S_summary.csv", index=False)
pd.set_option("display.width", 250)
print(t.pivot_table(index=["dataset", "method"], columns="k", values="mean_S").round(3).to_string())
pd.concat(cand).to_csv("out/bench_cases.csv", index=False)
