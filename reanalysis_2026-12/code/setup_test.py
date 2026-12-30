# Check parallel setup reproduces sequential setup exactly, and time both
import os, sys, time
name = sys.argv[1]
if name == "dermis": os.environ["FIX_RIK"] = "1"
import numpy as np
import rerun
from rerun import build, reset_seeds
import fastpatch; fastpatch.apply()
import wgmm_patch; wgmm_patch.apply("V3")
import parscan; parscan.enable_jax_cache()
import locat.locat as L
from locat.locat import LOCAT
if __name__ == "__main__":
    a, emb, kw_init, regcov, extra = build(name)
    out = {}
    for mode in ["sequential", "parallel"]:
        wgmm_patch._SEEN.clear()
        if mode == "parallel":
            import setuppar; setuppar.apply()
        reset_seeds()
        m = LOCAT(a, emb, 20, show_progress=False, n_bootstrap_inits=50, **kw_init)
        if regcov: m._reg_covar = 1e-6
        t = time.time(); m.background_pdf(weights_transform=L.clip_weights); dt = time.time() - t
        ps = np.geomspace(10 / a.n_obs, 0.9, 25)
        out[mode] = (m._background_pdf.copy(), m._n_components_waypoints.copy(), m._null_distribution.mean(ps), m._null_distribution.std(ps))
        print(f"{name} setup {mode}: {dt:.1f}s", flush=True)
    s, p = out["sequential"], out["parallel"]
    print("  waypoints identical:", np.array_equal(s[1], p[1]), "| background pdf identical:", np.allclose(s[0], p[0], rtol=1e-10, atol=0),
          "| null mean/sd identical:", np.allclose(s[2], p[2], rtol=1e-10, atol=0) and np.allclose(s[3], p[3], rtol=1e-10, atol=0))
