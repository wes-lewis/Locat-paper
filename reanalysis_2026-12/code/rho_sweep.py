# Recompute cell-share depletion p under different overdispersion / effective-n settings from saved per-lambda scans
# usage: python rho_sweep.py <tag> [<tag> ...]   e.g. pbmc3k_pl pbmc3k_perm
import sys, numpy as np, pandas as pd
from scipy.stats import betabinom, binom, false_discovery_control
from scipy.special import logsumexp

def dep_p(pl, n_trials, rho, floor=1e-12):
    best, m = None, 0
    for r in pl or []:
        if r["reason"] is not None: continue
        m += 1
        p0 = float(np.clip(r["p0_abs"], 1e-12, 1 - 1e-12)); k = int(np.rint(r["obs_prop"] * n_trials))
        if rho > 0:
            s = max(1 / rho - 1, 2.0)
            lp = np.log(max(betabinom.cdf(k, n_trials, p0 * s, (1 - p0) * s), np.finfo(float).tiny))
        else:
            lp = logsumexp([binom.logcdf(k - 1, n_trials, p0), binom.logpmf(k, n_trials, p0) + np.log(0.5)])
        best = lp if best is None or lp < best else best
    if m == 0: return 1.0
    p = np.exp(best)
    p = -np.expm1(m * np.log1p(-p)) if m > 1 else p
    return float(min(max(p, floor), 1 - 1e-15))

SETTINGS = [  # (label, use published n_trials (0.6 scale + sqrt(n) cap), rho)
    ("published: 0.6 scale + cap, rho=0.02", True, 0.02),
    ("0.6 scale + cap, rho=0", True, 0.0),
    ("0.6 scale + cap, rho=0.01", True, 0.01),
    ("0.6 scale + cap, rho=0.05", True, 0.05),
    ("no scale/cap (n = expressing cells), rho=0", False, 0.0),
    ("no scale/cap, rho=0.02", False, 0.02),
]
rows = []
for tag in sys.argv[1:]:
    d = pd.read_csv(f"out/rerun_{tag}.csv").set_index("gene")
    pl = pd.read_pickle(f"out/perlambda_{tag}.pkl")
    for lab, capped, rho in SETTINGS:
        p = np.array([dep_p(pl[g]["count"], int(pl[g]["n_trials"]) if capped else int(round(d.loc[g, "sample_size"])), rho)
                      for g in d.index])
        if lab.startswith("published"):
            ok = np.allclose(np.log10(p), np.log10(d.depletion_pval_count.values), atol=1e-6)
        iut = np.maximum(d.concentration_pval.values, p)
        q = false_discovery_control(iut)
        rows.append(dict(dataset=tag, setting=lab, genes=len(d), dep_p_lt_05=float((p < .05).mean()),
                         conc_p_lt_05=float((d.concentration_pval < .05).mean()),
                         iut_p_lt_05=float((iut < .05).mean()), bh_calls=int((q < .05).sum())))
    print(tag, "published setting reproduces saved p_dep:", ok)
out = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
out.to_csv("out/rho_sweep_" + "_".join(sys.argv[1:]) + ".csv", index=False)
