# Seed stability and fit quality per fitting configuration; identifiability check on flipping genes
import sys, re, numpy as np, pandas as pd
from scipy.stats import spearmanr
d = sys.argv[1]
CONF = ["base", "pi_equal", "pi_kmeans", "reg1e-3", "reg1e-2", "diag", "rtol1e-9"] + sys.argv[2:]
times = {}
for line in open(f"out/fitgrid_{d}.log"):
    mm = re.search(r"(\S+)_s(\d+): \d+ genes in ([\d.]+)s", line)
    if mm: times.setdefault(mm.group(1), []).append(float(mm.group(3)))
J = lambda x, y: round((x & y).sum() / max((x | y).sum(), 1), 2)
rows = []
for c in CONF:
    try:
        A = pd.read_csv(f"out/fitdiag/{d}_{c}_s13.csv").set_index("gene"); B = pd.read_csv(f"out/fitdiag/{d}_{c}_s14.csv").set_index("gene")
    except FileNotFoundError:
        continue
    m = A.join(B, lsuffix="_a", rsuffix="_b")
    sp = lambda col: round(spearmanr(m[col + "_a"], m[col + "_b"]).statistic, 3)
    ra, rb = [np.maximum(m["concentration_pval_" + s], m["depletion_pval_crossfit_" + s]) < .05 for s in "ab"]
    ca, cb = m.pval_published_rule_a < .05, m.pval_published_rule_b < .05
    rows.append(dict(config=c, z_spearman=sp("zscore"), raw_spearman=sp("raw_conc"), K_same=round(float((m.K_a == m.K_b).mean()), 2),
                     cf_ratio_spearman=sp("cf_ratio_l1"), published_J=J(ca, cb), revised_p05_J=J(ra, rb),
                     n_revised=f"{ra.sum()}/{rb.sum()}", mean_loglik=round(float(pd.concat([m.loglik_a, m.loglik_b]).mean()), 3),
                     median_iters=float(pd.concat([m.iters_a, m.iters_b]).median()), sec_per_run=round(float(np.mean(times.get(c, [np.nan]))), 1)))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))

# identifiability: among genes with the same K in both seeds, do large z differences come with equal or different likelihood?
A = pd.read_csv(f"out/fitdiag/{d}_base_s13.csv").set_index("gene"); B = pd.read_csv(f"out/fitdiag/{d}_base_s14.csv").set_index("gene")
m = A.join(B, lsuffix="_a", rsuffix="_b"); m = m[m.K_a == m.K_b].copy()
m["dz"] = (m.zscore_a - m.zscore_b).abs(); m["dll"] = (m.loglik_a - m.loglik_b).abs()
big = m[m.dz > 1.0]
print(f"\nbase, same-K genes: {len(m)}; with |dz|>1: {len(big)}")
if len(big):
    print("  among |dz|>1: median |dloglik| per weighted cell =", round(float(big.dll.median()), 4),
          "| share with |dloglik| < 0.01:", round(float((big.dll < 0.01).mean()), 2),
          "| share where higher-likelihood seed also has higher z:", round(float(((big.loglik_a > big.loglik_b) == (big.zscore_a > big.zscore_b)).mean()), 2))
    print("  among |dz|<=1: median |dloglik| =", round(float(m[m.dz <= 1].dll.median()), 4))
