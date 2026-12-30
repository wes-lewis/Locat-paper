# tau specificity of top-K genes under published vs revised rankings, all datasets
import sys, numpy as np, pandas as pd
from scipy.stats import false_discovery_control
from rerun import build

LAB = {"pbmc3k": "louvain", "kang_ctrl": "cell_type", "kang_stim": "cell_type", "dermis": "celltype"}
EX = ["Gata6", "Mfap5", "Qprt", "Napepld", "Kcnk2", "Ptn"]  # dermis examples from SI
rows, exrows = [], []
for name in sys.argv[1:]:
    a, *_ = build(name)
    lab = a.obs[LAB[name]].astype(str)
    cts = sorted(lab.unique())
    M = np.vstack([a.X[(lab == c).values].mean(0) for c in cts])
    rs = M.sum(0)
    pct = (a.X > 0).mean(0)
    tau = pd.Series(np.where((rs > 0) & (pct >= 0.0), M.max(0) / np.where(rs > 0, rs, 1), np.nan), index=a.var_names)
    d = pd.read_csv(f"out/rerun_{name}.csv").set_index("gene")
    d["p_iut"] = np.maximum(d.concentration_pval, d.depletion_pval_count)
    d["q"] = false_discovery_control(d.p_iut.values)
    d["dep_ratio"] = (d.obs_count / d.p0_count).fillna(1.0)
    nc = d.q >= 0.05
    R = {
        "published": d.sort_values("pval_published_rule", kind="mergesort").index,
        "revised by p": d.sort_values(["p_iut", "dep_ratio"], kind="mergesort").index,
        "revised calls, by depletion ratio": d.assign(nc=nc).sort_values(["nc", "dep_ratio"], kind="mergesort").index,
        "revised calls, by h_sens": d.assign(nc=nc).sort_values(["nc", "h_sens"], kind="mergesort").index,
        "concentration only": d.sort_values("concentration_pval", kind="mergesort").index,
    }
    for rn, r in R.items():
        v = [g for g in r if g in tau.index and not np.isnan(tau[g])]
        rows.append({"dataset": name, "ranking": rn, **{f"tau@{k}": round(float(np.mean(tau[v[:k]])), 3) for k in (100, 200, 400)}})
    if name == "dermis":
        pr = d.pval_published_rule.rank(method="min"); rr = d.assign(nc=nc).sort_values(["nc", "dep_ratio"]).index
        rpos = pd.Series(np.arange(1, len(rr) + 1), index=rr)
        for g in EX:
            if g in d.index:
                r = d.loc[g]
                exrows.append(dict(gene=g, published_p=r.pval_published_rule, published_pct=round(100 * (1 - pr[g] / len(d)), 1),
                                   revised_q=r.q, revised_called=bool(r.q < 0.05), revised_pct=round(100 * (1 - rpos[g] / len(d)), 1),
                                   p_conc=r.concentration_pval, p_dep_density=r.depletion_pval_density,
                                   p_dep_cell=r.depletion_pval_count, h_sens=r.h_sens, n_expr=int(r.sample_size)))
pd.set_option("display.width", 220)
t = pd.DataFrame(rows); print(t.pivot(index="ranking", columns="dataset").round(3).to_string())
t.to_csv("out/tau_all.csv", index=False)
if exrows:
    e = pd.DataFrame(exrows); print("\ndermis SI examples:"); print(e.to_string(index=False)); e.to_csv("out/dermis_examples.csv", index=False)
