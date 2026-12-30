# Compare fitting variants and seeds, separating per-gene fit variation from null-curve variation
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
rows = []
for d in sys.argv[1:]:
    L = lambda t: pd.read_csv(f"out/wgmm_check/{d}_{t}.csv").set_index("gene")
    R = {"V0": L("V0_fix"), "V1": L("V1_fix"), "V2": L("V2_fix"), "V3 s13": L("V3_fix_s13"), "V3 s14": L("V3_fix_s14"), "V3 s15": L("V3_fix_s15")}
    for a, b, lab in [("V0", "V1", "deterministic k-means++"), ("V1", "V2", "weighted loss"), ("V2", "V3 s13", "expressing only + pad"),
                      ("V3 s13", "V3 s14", "seed 13 vs 14"), ("V3 s13", "V3 s15", "seed 13 vs 15"), ("V3 s14", "V3 s15", "seed 14 vs 15")]:
        m = R[a].join(R[b], lsuffix="_a", rsuffix="_b")
        f = lambda c: round(spearmanr(m[c + "_a"], m[c + "_b"]).statistic, 3)
        ra, rb = [np.maximum(m["concentration_pval_" + s], m["depletion_pval_crossfit_" + s]) < .05 for s in "ab"]
        ca, cb = m.pval_published_rule_a < .05, m.pval_published_rule_b < .05
        J = lambda x, y: round((x & y).sum() / max((x | y).sum(), 1), 2)
        rows.append(dict(dataset=d, comparison=lab, z=f("zscore"), raw_conc=f("raw_conc"), null_sd=f("null_sd"),
                         K_same=round(float(np.mean(m.K_a == m.K_b)), 2), depl_cf=f("depletion_pval_crossfit"),
                         published_calls=f"{ca.sum()}/{cb.sum()} J={J(ca, cb)}", revised_p05=f"{ra.sum()}/{rb.sum()} J={J(ra, rb)}"))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
