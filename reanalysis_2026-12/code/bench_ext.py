# GSPA or LMD on a benchmark input (run with that method's own python)
# usage: python bench_ext.py <dataset> gspa|lmd
import os, sys, time, importlib.util
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path

name, method = sys.argv[1], sys.argv[2]
OUT = Path(f"out/bench/{name}")
if method == "gspa" and (OUT / "input_X.npz").exists():  # GSPA env has older anndata; read plain export
    import anndata as ad
    a = ad.AnnData(X=sp.load_npz(OUT / "input_X.npz"))
    a.var_names = pd.read_csv(OUT / "input_genes.csv")["gene"].astype(str).values
else:
    a = sc.read_h5ad(OUT / "input.h5ad")
t0 = time.time()
if method == "gspa":  # run_gspa_seeded.py, seed 0
    np.random.seed(0)
    import gspa
    X = a.X.toarray() if sp.issparse(a.X) else a.X.astype("float64")
    op = gspa.GSPA(random_state=0)
    op.construct_graph(X); op.build_diffusion_operator(); op.build_wavelet_dictionary()
    op.get_gene_embeddings(X.T)
    loc = op.calculate_localization()
    pd.DataFrame({"score": -np.asarray(loc)}, index=a.var_names).to_csv(OUT / "gspa.csv")  # negated: ascending
elif method == "lmd":  # run_lmd_seeded.py
    os.environ["R_HOME"] = os.environ.get("R_HOME", str(Path(sys.executable).parents[1] / "lib/R"))
    os.environ["R_DEFAULT_PACKAGES"] = "base,utils,stats,graphics,grDevices,methods"
    spec = importlib.util.spec_from_file_location("run_lmd", "Locat-paper/tools/run_lmd.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    from rpy2.robjects import conversion, default_converter, numpy2ri
    conversion.set_conversion(default_converter + numpy2ri.converter)
    s = mod.lmd_scores_from_adata(a, feature_space_key="X_pca", min_cells=5, max_time=2**10, knn=5,
                                  assume_counts=False, center_scale_pcs=False, normalize_names=False, debug=True)
    pd.DataFrame({"score": s.values}, index=s.index).to_csv(OUT / "lmd.csv")  # ascending
print(f"{name} {method} done in {(time.time()-t0)/60:.1f} min", flush=True)
