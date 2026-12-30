# Compare per-gene results across wgmm variants
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, false_discovery_control as bh
pairs = [("V0first", "V0", "V0 vs V0 repeat (run-to-run)"), ("V0", "V1", "deterministic k-means++"), ("V1", "V2", "weighted loss"),
         ("V2", "V3", "expressing cells only + pad"), ("V0", "V3", "total change")]
rows = []
for d in sys.argv[1:]:
    R = {v: pd.read_csv(f"out/wgmm_check/{d}_{v}.csv").set_index("gene") for v in ["V0first", "V0", "V1", "V2", "V3"]}
    for v, x in R.items():
        x["p_rev"] = np.maximum(x.concentration_pval, x.depletion_pval_crossfit)
    for a, b, lab in pairs:
        m = R[a].join(R[b], how="inner", lsuffix="_a", rsuffix="_b")
        def sp(c): return spearmanr(m[c + "_a"], m[c + "_b"]).statistic
        ca, cb = m.pval_published_rule_a < .05, m.pval_published_rule_b < .05
        ra, rb = m.p_rev_a < .05, m.p_rev_b < .05
        rows.append(dict(dataset=d, comparison=lab, genes=len(m),
                         conc_z_spearman=round(sp("zscore"), 4), max_abs_dz=round(float(np.abs(m.zscore_a - m.zscore_b).max()), 4),
                         depl_cell_spearman=round(sp("depletion_pval_count"), 4), depl_cf_spearman=round(sp("depletion_pval_crossfit"), 4),
                         K_same=round(float((m.K_a == m.K_b).mean()), 3),
                         pub_calls=f"{ca.sum()}/{cb.sum()} ({(ca != cb).sum()} differ)", rev_p05=f"{ra.sum()}/{rb.sum()} ({(ra != rb).sum()} differ)"))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
