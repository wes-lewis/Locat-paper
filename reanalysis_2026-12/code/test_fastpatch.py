# Check fast helpers reproduce Locat's dense versions exactly
import sys, time, numpy as np
from rerun import build
import fastpatch, locat.locat as L
from locat.locat import LOCAT
name = sys.argv[1]
a, emb, kw, rc, ex = build(name)
m_old = LOCAT(a, emb, 20, show_progress=False, **kw); m_new = LOCAT(a, emb, 20, show_progress=False, **kw)
t = time.time(); md_old = fastpatch.ORIG["min_dist"].fget(m_old); t_old = time.time() - t
fastpatch.apply()
t = time.time(); md_new = m_new.min_dist; t_new = time.time() - t
print(f"min_dist old {md_old:.12g} ({t_old:.1f}s, includes {a.n_obs}x{a.n_obs} distance matrix)  new {md_new:.12g} ({t_new:.2f}s)  rel diff {abs(md_old-md_new)/md_old:.2e}")
rng = np.random.default_rng(0); n = a.n_obs; mism = 0; tot = 0; to = tn = 0
for frac in np.r_[np.geomspace(0.001, 1.0, 30)]:
    for _ in range(10):
        w = np.zeros(n); w[rng.choice(n, max(6, int(frac * n)), replace=False)] = rng.random(max(6, int(frac * n))) + 0.1
        t = time.time(); r0 = fastpatch.ORIG["auto"](m_old, w); to += time.time() - t
        t = time.time(); r1 = m_new._auto_n_effective_weights(w, min_dist_cutoff=m_old.min_dist * 3); tn += time.time() - t
        mism += int(np.sum(r0 != r1)); tot += int(np.sum(w > 0))
print(f"effective-weights: {mism} cell-level mismatches out of {tot} expressing cells across 300 patterns | time old {to:.1f}s new {tn:.2f}s")
