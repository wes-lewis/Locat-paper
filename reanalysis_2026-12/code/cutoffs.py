# Effect-size cutoffs: call counts and random example genes by expressing-cell count and depletion ratio
# usage: python cutoffs.py <dataset>   (uses out/rerun_<dataset>_cf.csv)
import sys, os, numpy as np, pandas as pd, scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import false_discovery_control as bh
name = sys.argv[1]
if name == "dermis": os.environ["FIX_RIK"] = "1"
from rerun import build, reset_seeds

d = pd.read_csv(f"out/rerun_{name}_cf.csv").set_index("gene")
d["q"] = bh(np.maximum(d.concentration_pval, d.depletion_pval_crossfit).values)
d["ratio"] = (d.obs_count / d.p0_count)  # observed / expected share of expressing cells in depletion region
sig = d.q < 0.05
BINS = [0, 50, 200, 1000, np.inf]; BL = ["<50 cells", "50-200", "200-1000", ">1000"]
d["nbin"] = pd.cut(d.sample_size, BINS, labels=BL, right=False)
CUTS = [None, 0.7, 0.5, 0.3]

rows = []
for c in CUTS:
    call = sig & ((d.ratio <= c) if c else True)
    r = {"cutoff": "q<0.05 only" if c is None else f"q<0.05 & ratio<={c}", "total": int(call.sum())}
    for b in BL: r[b] = int((call & (d.nbin == b)).sum())
    rows.append(r)
t = pd.DataFrame(rows); t.insert(0, "dataset", name)
print(t.to_string(index=False)); t.to_csv(f"out/cutoffs_{name}.csv", index=False)

# figure: rows = cell-count bins, column groups = ratio bands among significant genes
BANDS = [("ratio <= 0.3\n(passes all)", 0, 0.3), ("0.3-0.5\n(passes 0.5, 0.7)", 0.3, 0.5),
         ("0.5-0.7\n(passes 0.7 only)", 0.5, 0.7), ("> 0.7\n(fails all cutoffs)", 0.7, np.inf)]
NPER = 2
a, *_ = build(name)
reset_seeds()
if "X_umap" not in a.obsm:
    if name == "dermis": sc.pp.neighbors(a, n_neighbors=15, n_pcs=30); sc.tl.umap(a, min_dist=0.3, random_state=13)
    else: sc.pp.neighbors(a); sc.tl.umap(a)
U = a.obsm["X_umap"]
rng = np.random.default_rng(13)
fig, axes = plt.subplots(len(BL), len(BANDS) * NPER, figsize=(2.6 * len(BANDS) * NPER, 3.0 * len(BL)))
picked = []
for i, b in enumerate(BL):
    for j, (lab, lo, hi) in enumerate(BANDS):
        pool = d[sig & (d.nbin == b) & (d.ratio > lo) & (d.ratio <= hi)].index.tolist()
        genes = list(rng.choice(pool, size=min(NPER, len(pool)), replace=False)) if pool else []
        for k in range(NPER):
            ax = axes[i, j * NPER + k]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if i == 0 and k == 0: ax.set_title(lab, fontsize=10, loc="left", fontweight="bold")
            if j == 0 and k == 0: ax.set_ylabel(b, fontsize=11, fontweight="bold")
            if k >= len(genes):
                ax.text(0.5, 0.5, "none" if not pool else "", ha="center", transform=ax.transAxes, color="gray"); continue
            g = genes[k]; x = np.asarray(a[:, g].X).ravel(); e = x > 0
            ax.scatter(U[:, 0], U[:, 1], s=1, c="#d9d9d9", linewidths=0, rasterized=True)
            o = np.argsort(x[e])
            ax.scatter(U[e, 0][o], U[e, 1][o], s=2, c=x[e][o], cmap="Reds", vmin=0, vmax=np.percentile(x[e], 99), linewidths=0, rasterized=True)
            r = d.loc[g]
            ax.text(0.0, -0.02, f"{g}\nratio={r.ratio:.2f} q={r.q:.1g}\nn={int(r.sample_size)} pool={len(pool)}", transform=ax.transAxes, fontsize=7, va="top", family="monospace")
            picked.append(dict(gene=g, nbin=b, band=lab.split(chr(10))[0], ratio=r.ratio, q=r.q, n_expr=int(r.sample_size)))
fig.suptitle(f"{name}: significant genes (cross-fit, IUT, BH q<0.05) by expressing-cell count (rows) and depletion ratio (columns); "
             f"{NPER} random genes per cell", fontsize=12, x=0.01, ha="left")
fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.04, wspace=0.05, hspace=0.45)
fig.savefig(f"out/fig_cutoffs_{name}.png", dpi=120)
pd.DataFrame(picked).to_csv(f"out/cutoff_examples_{name}.csv", index=False)
print("saved", name)
