# Final benchmark evaluation with the stable revised Locat; example cases; UMAP figures
# usage: RATIO_CUT=0.7 python eval_stable.py pbmc3k kang_ctrl kang_stim dermis
import os, sys, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import false_discovery_control as bh

CUT = float(os.environ.get("RATIO_CUT", 0.7))
CT = {"pbmc3k": "louvain", "kang_ctrl": "cell_type", "kang_stim": "cell_type", "dermis": "celltype"}
PCT = {"pbmc3k": 0.05, "dermis": 0.05, "kang_ctrl": 0.0, "kang_stim": 0.0}
OTHERS = ["gspa", "lmd", "hotspot", "haystack", "spectralrh", "gini", "wilcoxon"]
LABEL = {"gspa": "GSPA", "lmd": "LMD", "hotspot": "Hotspot", "haystack": "Haystack", "spectralrh": "SpectralRH", "gini": "GiniClust", "wilcoxon": "Scanpy Wilcoxon"}
KS = [50, 100, 200]

def S_score(a, ct, thr):
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    lab = a.obs[ct].astype(str).values; cts = sorted(set(lab))
    M = np.vstack([X[lab == c].mean(0) for c in cts]); rs = M.sum(0); pct = (X > 0).mean(0)
    return pd.Series(np.where((rs > 0) & (pct >= thr), M.max(0) / np.where(rs > 0, rs, 1), np.nan), index=a.var_names), len(cts)

def panel(ax, a, U, g, txt):
    x = np.asarray(a[:, g].X.todense() if sp.issparse(a.X) else a[:, g].X).ravel(); e = x > 0
    ax.scatter(U[:, 0], U[:, 1], s=1, c="#d9d9d9", linewidths=0, rasterized=True)
    o = np.argsort(x[e])
    ax.scatter(U[e, 0][o], U[e, 1][o], s=2, c=x[e][o], cmap="Reds", vmin=0, vmax=np.percentile(x[e], 99) if e.any() else 1, linewidths=0, rasterized=True)
    ax.set_title(g, fontsize=10, fontweight="bold", loc="left"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.text(0, -0.02, txt, transform=ax.transAxes, fontsize=6.5, va="top", family="monospace")

S_rows, cnt_rows, cases = [], [], []
for name in sys.argv[1:]:
    B = Path(f"out/bench/{name}")
    a = sc.read_h5ad(B / "input.h5ad"); S, K = S_score(a, CT[name], PCT[name]); valid = S.dropna()
    st = pd.read_csv(B / "locat_stable.csv").set_index("gene")
    st["q"] = bh(np.maximum(st.concentration_pval, st.depletion_pval_crossfit).values)
    today = pd.read_csv(B / "locat.csv").set_index("gene")
    for c in [0.5, 0.6, 0.7, 0.8]:
        cnt_rows.append(dict(dataset=name, cutoff=c, calls=int(((st.q < .05) & (st.cf_ratio_l1 <= c)).sum()),
                             q_only=int((st.q < .05).sum()), today_calls=int((today.pval_published_rule < .05).sum())))
    st["called"] = (st.q < .05) & (st.cf_ratio_l1 <= CUT)
    R = {"Locat (today)": today.sort_values("pval_published_rule", kind="mergesort").index.tolist(),
         "Locat (stable revised)": st.assign(nc=(~st.called).astype(int)).sort_values(["nc", "h_sens", "q"], kind="mergesort").index.tolist()}
    for m in OTHERS:
        f = B / f"{m}.csv"
        if f.exists(): R[LABEL[m]] = pd.read_csv(f, index_col=0)["score"].sort_values(kind="mergesort").index.tolist()
    for meth, r in R.items():
        v = [g for g in r if g in valid.index]
        for k in KS:
            x = valid[v[:k]].values
            S_rows.append(dict(dataset=name, method=meth, k=k, mean_S=x.mean(), ci95=1.96 * x.std(ddof=1) / np.sqrt(len(x))))
    # example cases
    P = pd.DataFrame({meth: pd.Series(100 * (1 - np.arange(len(r)) / len(r)), index=r) for meth, r in R.items() if meth in LABEL.values()})
    oth = list(P.columns)
    top100 = {m: set([g for g in R[m] if g in valid.index][:100]) for m in oth}
    d = pd.DataFrame(index=st.index)
    d["S"] = S.reindex(d.index); d["called"] = st.called; d["q"] = st.q; d["cf_ratio"] = st.cf_ratio_l1; d["h_sens"] = st.h_sens; d["n_expr"] = st.sample_size
    d["others_median_pct"] = P.reindex(d.index)[oth].median(axis=1)
    d["others_n_top100"] = [sum(g in t for t in top100.values()) for g in d.index]
    d["others_top100_names"] = [",".join(m for m in oth if g in top100[m]) for g in d.index]
    hiS, loS = d.S >= valid.quantile(0.9), d.S <= valid.quantile(0.25)
    groups = {
        "locat_wins": (d.called & hiS & (d.others_median_pct < 70) & (d.others_n_top100 <= 1), "S", False,
                       "Called by Locat (stable), high specificity (top 10% S), ranked low by other methods (median percentile <70, in at most 1 top-100)"),
        "locat_misses": (~d.called & hiS & (d.others_n_top100 >= 3), "S", False,
                         "Not called by Locat (stable), high specificity, in >=3 other methods' top-100"),
        "others_questionable": (~d.called & loS & (d.others_n_top100 >= 3), "others_n_top100", False,
                                "In >=3 other methods' top-100, low specificity (bottom 25% S), not called by Locat"),
        "locat_questionable": (d.called & loS, "S", True, "Called by Locat (stable), low specificity (bottom 25% S)"),
    }
    if "X_umap" not in a.obsm: sc.tl.umap(a, random_state=13)
    U = a.obsm["X_umap"]
    for key, (mask, col, asc, title) in groups.items():
        sub = d[mask].sort_values(col, ascending=asc)
        cases.append(sub.assign(dataset=name, case=key).reset_index().rename(columns={"index": "gene"}))
        if len(sub) == 0: continue
        genes = sub.index[:12].tolist(); ncol = 6; nrow = int(np.ceil(len(genes) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.6 * nrow), squeeze=False)
        for i, ax in enumerate(axes.ravel()):
            if i >= len(genes): ax.axis("off"); continue
            g = genes[i]; r = d.loc[g]
            panel(ax, a, U, g, f"S={r.S:.2f} q={r.q:.1g} ratio={r.cf_ratio:.2f}\nh_sens={r.h_sens:.2f} n={int(r.n_expr)}\nothers top100: {r.others_top100_names or '-'}")
        fig.suptitle(f"{name}: {title}  (n={len(sub)}; first {len(genes)} shown, ordered by {col})", fontsize=11, x=0.01, ha="left")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.06, wspace=0.05, hspace=0.55)
        fig.savefig(f"out/fig_cases_{name}_{key}.png", dpi=120); plt.close(fig)
    print(name, {k: int(v[0].sum()) for k, v in groups.items()}, flush=True)

t = pd.DataFrame(S_rows); t.to_csv("out/bench_S_stable.csv", index=False)
pd.set_option("display.width", 250)
print(t.pivot_table(index=["dataset", "method"], columns="k", values="mean_S").round(3).to_string())
print(pd.DataFrame(cnt_rows).to_string(index=False)); pd.DataFrame(cnt_rows).to_csv("out/stable_call_counts.csv", index=False)
pd.concat(cases).to_csv("out/bench_cases_stable.csv", index=False)
