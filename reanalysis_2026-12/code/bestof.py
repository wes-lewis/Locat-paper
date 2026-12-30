# Emulate a correct multi-start fit: per gene, pick the best-BIC fit among seeds; compare two disjoint triplets
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
d, dim = sys.argv[1], int(sys.argv[2])
J = lambda x, y: round((x & y).sum() / max((x | y).sum(), 1), 2)
for conf in ["base", "diag"]:
    R = {s: pd.read_csv(f"out/fitdiag/{d}_{conf}_s{s}.csv").set_index("gene") for s in range(13, 19)}
    npar = lambda K: K * dim + K * (2 * dim if conf == "diag" else dim * (dim + 1) // 2) - K * dim * (conf == "diag") + K - 1
    for s, x in R.items():
        n = x.sample_size.clip(lower=2)
        x["bic"] = -2 * n * x.loglik + x.K.map(npar) * np.log(n)
    def best(seeds):
        stack = pd.concat({s: R[s] for s in seeds}, names=["seed"]).reset_index()
        return stack.loc[stack.groupby("gene").bic.idxmin()].set_index("gene")
    def cmp(a, b, lab):
        m = a.join(b, lsuffix="_a", rsuffix="_b")
        ra, rb = [np.maximum(m["concentration_pval_" + s], m["depletion_pval_crossfit_" + s]) < .05 for s in "ab"]
        ca, cb = m.pval_published_rule_a < .05, m.pval_published_rule_b < .05
        print(f"  {conf:5s} {lab:28s} z {spearmanr(m.zscore_a, m.zscore_b).statistic:.3f} | raw {spearmanr(m.raw_conc_a, m.raw_conc_b).statistic:.3f} | "
              f"K same {np.mean(m.K_a == m.K_b):.2f} | published J {J(ca, cb)} | revised J {J(ra, rb)} ({ra.sum()}/{rb.sum()})")
    singles = [(13, 16), (14, 17), (15, 18)]
    for a, b in singles: cmp(R[a], R[b], f"single seed {a} vs {b}")
    cmp(best([13, 14, 15]), best([16, 17, 18]), "best-of-3 vs best-of-3")
