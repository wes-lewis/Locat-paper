# Seed stability (13 vs 14) per configuration
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
J = lambda x, y: round((x & y).sum() / max((x | y).sum(), 1), 2)
rows = []
for d in sys.argv[1:]:
    for c in ["base", "fastv3", "diag_ms3", "diag_ms3_null"]:
        try:
            a = pd.read_csv(f"out/fitdiag/{d}_{c}_s13.csv").set_index("gene"); b = pd.read_csv(f"out/fitdiag/{d}_{c}_s14.csv").set_index("gene")
        except FileNotFoundError:
            continue
        m = a.join(b, lsuffix="_a", rsuffix="_b")
        sp = lambda col: round(spearmanr(m[col + "_a"], m[col + "_b"]).statistic, 3)
        ra, rb = [np.maximum(m["concentration_pval_" + s], m["depletion_pval_crossfit_" + s]) < .05 for s in "ab"]
        ca, cb = m.pval_published_rule_a < .05, m.pval_published_rule_b < .05
        za, zb = m.zscore_a, m.zscore_b
        top = lambda z: set(z.sort_values(ascending=False).index[:40])
        rows.append(dict(dataset=d, config=c, z=sp("zscore"), raw=sp("raw_conc"), K_same=round(float((m.K_a == m.K_b).mean()), 2),
                         depl_cf=sp("depletion_pval_crossfit"), top40_z_overlap=round(len(top(za) & top(zb)) / 40, 2),
                         published_calls_J=J(ca, cb), revised_calls_J=J(ra, rb), n_revised=f"{ra.sum()}/{rb.sum()}"))
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
