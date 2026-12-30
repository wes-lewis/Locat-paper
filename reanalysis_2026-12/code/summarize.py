# Summarize reruns: reproduction check + beta0 x combination grid
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, false_discovery_control

A = 0.05
SAVED = {"dermis": "out/iut_all_dermis.csv", "kang_ctrl": "out/iut_all_kang_ctrl.csv", "kang_stim": "out/iut_all_kang_stim.csv"}

def cauchy(pc, pd_):
    a = np.clip(np.c_[pc, pd_], 1e-15, 1 - 1e-15)
    return 0.5 - np.arctan(np.tan((0.5 - a) * np.pi).mean(1)) / np.pi

def pen(p, hs, hn):
    return 1 - (1 - p) * (1 - 0.05 * hs) * (1 - 0.12 * hn)

rows, repro = [], []
for name in sys.argv[1:]:
    d = pd.read_csv(f"out/rerun_{name}.csv")
    pc, hs, hn = d.concentration_pval.values, d.h_size.values, d.h_sens.values
    pub = d.pval_published_rule.values < A
    base = dict(dataset=name, genes=len(d))
    rows.append({**base, "row": "concentration p<0.05", "n": int((pc < A).sum())})
    for b0 in ["density", "count"]:
        pdp = d[f"depletion_pval_{b0}"].values
        rows.append({**base, "row": f"depletion p<0.05 [{b0}]", "n": int((pdp < A).sum())})
        for comb, p in [("cauchy", cauchy(pc, pdp)), ("iut", np.maximum(pc, pdp))]:
            for usepen in [True, False]:
                pp = pen(p, hs, hn) if usepen else p
                call = pp < A
                rows.append({**base, "row": f"{b0} | {comb} | {'penalized' if usepen else 'no penalty'}",
                             "n": int(call.sum()), "overlap_with_published": int((call & pub).sum())})
            if comb == "iut":
                q = false_discovery_control(p)
                call = q < A
                rows.append({**base, "row": f"{b0} | iut | BH q<0.05, no penalty", "n": int(call.sum()),
                             "overlap_with_published": int((call & pub).sum())})
    # beta0 inflation at lambda=1
    infl = (d.p0_density_l1 - d.p0_count_l1).dropna()
    rows.append({**base, "row": "median beta0 density minus count at lambda=1", "n": round(float(infl.median()), 4)})
    if name in SAVED:
        s = pd.read_csv(SAVED[name]).set_index("gene_name")
        m = d.set_index("gene").join(s[["pval", "concentration_pval", "depletion_pval"]], rsuffix="_saved", how="inner")
        repro.append(dict(dataset=name, genes_matched=len(m), saved_genes=len(s),
                          spearman_final_p=spearmanr(m.pval_published_rule, m.pval).statistic,
                          spearman_conc_p=spearmanr(m.concentration_pval, m.concentration_pval_saved).statistic,
                          spearman_depl_p=spearmanr(m.depletion_pval_density, m.depletion_pval).statistic,
                          calls_rerun=int((m.pval_published_rule < A).sum()), calls_saved=int((m.pval < A).sum()),
                          calls_both=int(((m.pval_published_rule < A) & (m.pval < A)).sum())))
out = pd.DataFrame(rows)
wide = out.pivot_table(index="row", columns="dataset", values="n", aggfunc="first", sort=False)
ov = out.pivot_table(index="row", columns="dataset", values="overlap_with_published", aggfunc="first", sort=False)
pd.set_option("display.width", 250)
print(wide.to_string()); print("\noverlap with published-rule calls (same rerun):"); print(ov.dropna(how="all").to_string())
out.to_csv("out/summary_grid_long.csv", index=False)
if repro:
    r = pd.DataFrame(repro); print("\nreproduction vs saved results:"); print(r.to_string(index=False)); r.to_csv("out/reproduction_check.csv", index=False)
