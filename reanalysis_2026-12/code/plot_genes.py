# Gene UMAPs: top/bottom of overlap, published-only, revised-only call sets
# usage: python plot_genes.py <dataset> [n_per_row]
import sys, numpy as np, pandas as pd, scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import false_discovery_control
from rerun import build, reset_seeds

A = 0.05
name = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6

d = pd.read_csv(f"out/rerun_{name}.csv").set_index("gene")
d["p_iut_count"] = np.maximum(d.concentration_pval, d.depletion_pval_count)
d["q_revised"] = false_discovery_control(d.p_iut_count.values)
pub = d.pval_published_rule < A
rev = d.q_revised < A

a, emb, *_ = build(name)
# plotting embedding: UMAP as in the paper notebooks
if "X_umap" not in a.obsm:
    reset_seeds()
    if name == "dermis":
        sc.pp.neighbors(a, n_neighbors=15, n_pcs=30); sc.tl.umap(a, min_dist=0.3, random_state=13)
    else:
        sc.pp.neighbors(a); sc.tl.umap(a)
U = a.obsm["X_umap"]

def label(g):
    r = d.loc[g]
    return (f"published p={r.pval_published_rule:.3g} | revised q={r.q_revised:.3g}\n"
            f"p_conc={r.concentration_pval:.2g}  p_dep dens={r.depletion_pval_density:.2g} cell={r.depletion_pval_count:.2g}\n"
            f"h_sens={r.h_sens:.2f}  n_expr={int(r.sample_size)}")

def panel(ax, g):
    x = np.asarray(a[:, g].X).ravel()
    e = x > 0
    ax.scatter(U[:, 0], U[:, 1], s=2, c="#d9d9d9", linewidths=0, rasterized=True)
    o = np.argsort(x[e])
    ax.scatter(U[e, 0][o], U[e, 1][o], s=3, c=x[e][o], cmap="Reds", vmin=0,
               vmax=np.percentile(x[e], 99) if e.any() else 1, linewidths=0, rasterized=True)
    ax.set_title(g, fontsize=11, fontweight="bold", loc="left")
    ax.text(0.0, -0.02, label(g), transform=ax.transAxes, fontsize=6.5, va="top", family="monospace")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

groups = {
    "overlap": (pub & rev, "q_revised", "Called by BOTH published and revised"),
    "published_only": (pub & ~rev, "pval_published_rule", "Called by PUBLISHED only (lost under revision)"),
    "revised_only": (~pub & rev, "q_revised", "Called by REVISED only (gained under revision)"),
}
print(name, "published", int(pub.sum()), "revised", int(rev.sum()),
      {k: int(v[0].sum()) for k, v in groups.items()})
for key, (mask, col, title) in groups.items():
    sub = d[mask].sort_values([col, "p_iut_count" if col == "q_revised" else "concentration_pval"])
    if len(sub) == 0: continue
    top, bot = list(sub.index[:N]), list(sub.index[-N:][::-1])
    fig, axes = plt.subplots(2, N, figsize=(3.1 * N, 8.2))
    axes = np.atleast_2d(axes)
    for j in range(N):
        for i, lst in enumerate([top, bot]):
            ax = axes[i, j]
            if j < len(lst): panel(ax, lst[j])
            else: ax.axis("off")
    rank = "revised q" if col == "q_revised" else "published p"
    fig.text(0.01, 0.97, f"{name}: {title}  (n={len(sub)})", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.94, f"Top row: most significant by {rank}.  Bottom row: least significant (closest to threshold) by {rank}.  "
             f"Revised = cell-share depletion, IUT max(p_conc, p_dep), BH q<0.05, no penalties.", fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.08, hspace=0.42)
    fig.savefig(f"out/fig_{name}_{key}.png", dpi=130)
    plt.close(fig)
    sub.assign(group=key).to_csv(f"out/genes_{name}_{key}.csv")
print("saved figures")
