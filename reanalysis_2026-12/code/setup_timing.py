# Time each setup stage (parallel setup, stable configuration)
import os, sys, time
name = sys.argv[1]
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np
import rerun
from rerun import build, reset_seeds
import fastpatch; fastpatch.apply()
import wgmm_patch; wgmm_patch.apply("V3")
import parscan; parscan.enable_jax_cache()
import setuppar; setuppar.apply()
import locat.locat as L
from locat.locat import LOCAT
T = {}
def timed(cls, meth):
    f = getattr(cls, meth)
    def w(self, *a, **k):
        t = time.time(); r = f(self, *a, **k); T[meth] = T.get(meth, 0) + time.time() - t; return r
    setattr(cls, meth, w)
for meth in ["background_n_components_init", "estimate_null_parameters", "fit_wgmm"]:
    timed(L.LOCAT, meth)
if __name__ == "__main__":
    a, emb, kw_init, regcov, extra = build(name)
    reset_seeds()
    m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
    if regcov: m._reg_covar = 1e-6
    t = time.time(); m.background_pdf(weights_transform=L.clip_weights); tot = time.time() - t
    print(f"{name}: setup total {tot:.1f}s | component search {T['background_n_components_init']:.1f}s | null curve {T['estimate_null_parameters']:.1f}s | "
          f"fits in parent process {T.get('fit_wgmm', 0):.1f}s (the 10 averaged background fits)", flush=True)
