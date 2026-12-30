# Compare effect sizes (full-data ratio, cross-fitted ratio at lambda 1 and 1.5, h_sens) on benchmark data
import sys, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path
from scipy.stats import false_discovery_control as bh
from sklearn.metrics import roc_auc_score

CT = {"pbmc3k": "louvain", "kang_ctrl": "cell_type", "kang_stim": "cell_type", "dermis": "celltype"}
PCT = {"pbmc3k": 0.05, "dermis": 0.05, "kang_ctrl": 0.0, "kang_stim": 0.0}
OTHERS = ["gspa", "lmd", "hotspot", "haystack", "spectralrh", "gini", "wilcoxon"]
EFF = {"ratio_full": "ratio_full", "cf_ratio_l1": "cf_ratio_l1", "cf_ratio_l1.5": "cf_ratio_l1p5", "h_sens": "h_sens"}  # lower = more localized

def S_score(a, ct, pct_thresh):
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    lab = a.obs[ct].astype(str).values; cts = sorted(set(lab))
    M = np.vstack([X[lab == c].mean(0) for c in cts]); rs = M.sum(0); pct = (X > 0).mean(0)
    return pd.Series(np.where((rs > 0) & (pct >= pct_thresh), M.max(0) / np.where(rs > 0, rs, 1), np.nan), index=a.var_names)

rows, auc_rows, gene_rows = [], [], []
for name in sys.argv[1:]:
    B = Path(f"out/bench/{name}")
    a = sc.read_h5ad(B / "input.h5ad"); S = S_score(a, CT[name], PCT[name])
    d = pd.read_csv(B / "locat.csv").set_index("gene")
    d["ratio_full"] = d.obs_count / d.p0_count
    d["q"] = bh(np.maximum(d.concentration_pval, d.depletion_pval_crossfit).values)
    d["S"] = S.reindex(d.index)
    sig = d[(d.q < 0.05) & d.S.notna()].copy()
    # other methods' top-100 membership, to define misses and others' questionable picks
    top = {}
    for m in OTHERS:
        f = B / f"{m}.csv"
        if f.exists():
            s = pd.read_csv(f, index_col=0)["score"].sort_values(kind="mergesort")
            top[m] = set([g for g in s.index if g in S.dropna().index][:100])
    d["others_top100"] = [sum(g in t for t in top.values()) for g in d.index]
    hiS, loS = d.S >= d.S.quantile(0.9), d.S <= d.S.quantile(0.25)
    miss_pool = d[(d.others_top100 >= 3) & hiS].index           # genes other methods agree on with high specificity
    bad_pool = d[(d.others_top100 >= 3) & loS].index            # genes other methods agree on with low specificity
    n_pub = int((d.pval_published_rule < 0.05).sum())
    for lab, col in EFF.items():
        x = sig[col]
        ok = x.notna()
        y = sig.S >= d.S.quantile(0.9); yl = sig.S <= d.S.quantile(0.25)
        msk = ok & (y | yl)
        auc = roc_auc_score(y[msk], -x[msk]) if msk.sum() > 10 and y[msk].nunique() == 2 else np.nan
        # matched-count cutoff: same number of calls as the published method
        cut = x[ok].sort_values().iloc[min(n_pub, ok.sum()) - 1] if ok.sum() else np.nan
        call = sig.index[ok & (x <= cut)]
        ranked = sig[ok].sort_values(col, kind="mergesort").index
        rows.append(dict(dataset=name, effect=lab, AUROC_highS_vs_lowS=round(float(auc), 3),
                         S_top50=round(float(d.S[ranked[:50]].mean()), 3), S_top100=round(float(d.S[ranked[:100]].mean()), 3),
                         S_top200=round(float(d.S[ranked[:200]].mean()), 3),
                         matched_cutoff=round(float(cut), 3), n_calls=len(call), S_of_calls=round(float(d.S[call].mean()), 3),
                         misses_recovered=f"{len(set(call) & set(miss_pool))}/{len(miss_pool)}",
                         others_lowS_called=f"{len(set(call) & set(bad_pool))}/{len(bad_pool)}"))
    pubcall = d.index[d.pval_published_rule < 0.05]
    rows.append(dict(dataset=name, effect="published method", n_calls=len(pubcall), S_of_calls=round(float(d.S[pubcall].mean()), 3),
                     misses_recovered=f"{len(set(pubcall) & set(miss_pool))}/{len(miss_pool)}",
                     others_lowS_called=f"{len(set(pubcall) & set(bad_pool))}/{len(bad_pool)}"))
    g = d.loc[list(miss_pool) + list(bad_pool), ["S", "others_top100", "q", "ratio_full", "cf_ratio_l1", "cf_ratio_l1p5", "h_sens", "pval_published_rule", "sample_size"]].copy()
    g["group"] = ["others agree, high S"] * len(miss_pool) + ["others agree, low S"] * len(bad_pool); g["dataset"] = name
    gene_rows.append(g)
pd.set_option("display.width", 250)
t = pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv("out/effects_summary.csv", index=False)
pd.concat(gene_rows).to_csv("out/effects_genes.csv")
