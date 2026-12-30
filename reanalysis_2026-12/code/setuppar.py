# Parallel versions of Locat's setup steps (null curve, background component search); same computations as Locat
import os, copy, pickle, numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import locat.locat as L
import parscan

N_WORKERS = int(os.environ.get("SETUP_WORKERS", 16))
_M = [None]

def _init(blob, variant):
    parscan._init_worker(variant, 1)
    _M[0] = pickle.loads(blob)

def _null_task(args):
    idx, n_comp = args
    m = _M[0]
    gp = np.zeros(m.n_cells, dtype=m._dtype); gp[idx] = 1
    g1 = m.signal_gmm(weights=gp, n_comp=n_comp)
    i1 = gp > 0
    lt = L.ltst_score_func(m._background_pdf[i1], g1.pdf(m._embedding[i1, :]), float(np.mean(i1)))
    w = gp[i1] / gp[i1].sum()
    return float(np.dot(w, lt))

def _bg_task(args):
    n_comp, weights, k = args
    import wgmm_patch
    wgmm_patch.FORCE_K[0] = k
    m = _M[0]
    g = m.fit_wgmm(n_comp, weights=weights)
    wgmm_patch.FORCE_K[0] = None
    return g, g.pdf(m._embedding), g.loglikelihood_by_component(m._embedding, np.ones(shape=m.n_cells))

def _bic_task(args):
    i, w, n_for_log, cost = args
    m = _M[0]
    p = m.fit_wgmm(n_comp=i, weights=w).pdf(m._embedding)
    return cost * i * np.log(n_for_log) - np.sum(2 * np.log(p[p > 0]))

def _consume_seeds(tasks):
    # advance the parent's per-fit seed counters exactly as sequential fitting would
    import wgmm_patch
    for i, w in tasks:
        wgmm_patch._init_seed(np.asarray(w, dtype=np.float64) / np.sum(w), i)

def _pool(m, variant):
    parscan.limit_worker_threads(1)
    lite = copy.copy(m); lite._X = None; lite._adata = m._adata[:, :1].copy(); lite.n_genes = 1
    return ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("spawn"),
                               initializer=_init, initargs=(pickle.dumps(lite, protocol=pickle.HIGHEST_PROTOCOL), variant))

def estimate_null_parameters_par(self, fractions=None, n_reps=50):
    # identical construction to Locat: same pseudo-gene draws (same rng order), same statistic, mean and SD
    if fractions is None:
        fractions = 10 ** np.linspace(np.log10(10 / self.n_cells), 0, 7)
    self.background_pdf()
    tasks, frac_of = [], []
    for frac in fractions:
        n_pos = min(max(5, int(round(frac * self.n_cells))), self.n_cells - 1)
        for _ in range(n_reps):
            mask = np.zeros(self.n_cells, dtype=bool)
            mask[self._rng.choice(self.n_cells, n_pos, replace=False)] = True
            gp = mask.astype(self._dtype)
            cg = self._auto_n_effective_weights(gp)
            if cg is None:
                n_comp = 1
            else:
                li = cg > 0
                n_comp = self.auto_n_components(self._embedding[li, :], gp[li], li)
            tasks.append((np.flatnonzero(mask), n_comp)); frac_of.append(frac)
    with _pool(self, os.environ.get("WGMM_VARIANT", "V3")) as ex:
        vals = np.array(list(ex.map(_null_task, tasks, chunksize=4)))
    for idx, n_comp in tasks:  # null pseudo-gene fits go through signal_gmm -> fit_wgmm with these weights
        w = np.zeros(self.n_cells); w[idx] = 1
        import wgmm_patch; wgmm_patch._init_seed(w / w.sum(), n_comp)
    frac_of = np.array(frac_of)
    sc = np.array([[f, vals[frac_of == f].mean(), vals[frac_of == f].std() + 1e-9] for f in fractions])
    self._null_distribution = L.LOCATNullDistribution.from_estimates(p=sc[:, 0], means=sc[:, 1], stds=sc[:, 2])

def background_n_components_init_par(self, weights_transform=None, min_points=10, n_reps=30):
    # same waypoints, weights, subsample draws and BIC formulas as Locat; fits run in parallel
    self._n_components_waypoints = np.zeros(shape=(3, 2))
    self._n_components_waypoints[0, 0] = min_points
    self._n_components_waypoints[1, 0] = int(np.sqrt(self.n_cells))
    self._n_components_waypoints[2, 0] = self.n_cells
    self._n_components_waypoints[0, 1] = 1
    cost = self.n_dims * (self.n_dims + 3) / 2
    if weights_transform is not None:
        Xd = self.W_t.copy()
        for i in range(self.n_genes):
            Xd[:, i] = weights_transform(Xd[:, i])
        weights = np.asarray(Xd.sum(axis=1), dtype=self._dtype)
    else:
        weights = np.ones((self.n_cells,), dtype=self._dtype)
    weights = np.clip(weights, self._dtype.type(1e-6), np.inf).astype(self._dtype, copy=False)
    s = float(weights.sum())
    weights = (weights / s) if s > 0 else np.full_like(weights, 1.0 / len(weights))
    weights[~np.isfinite(weights)] = self._dtype.type(1.0 / len(weights))
    with _pool(self, os.environ.get("WGMM_VARIANT", "V3")) as ex:
        lo, hi, bic = 1, 10, []
        while True:
            bic += list(ex.map(_bic_task, [(i, weights, self.n_cells, cost) for i in range(lo, hi)]))
            _consume_seeds([(i, weights) for i in range(lo, hi)])
            self._n_components_waypoints[2, 1] = np.argmin(bic) + 1
            if self._n_components_waypoints[2, 1] >= len(bic) - 2:
                lo, hi = hi, hi + 5
            else:
                break
        n = np.max([min_points + 1, int(np.ceil(np.sqrt(self.n_cells)))])
        kmax = int(self._n_components_waypoints[2, 1])
        o = np.arange(self.n_cells)
        wgs = np.zeros(shape=(self.n_cells, n_reps))
        for r in range(n_reps):
            self._rng.shuffle(o)
            wgs[o < n, r] = weights[o < n]
        wgs = wgs / np.sum(wgs, axis=0)
        tasks = [(i, wgs[:, r], n, cost) for r in range(n_reps) for i in range(1, kmax + 1)]
        b = np.array(list(ex.map(_bic_task, tasks, chunksize=4))).reshape(n_reps, kmax).T
        _consume_seeds([(t[0], t[1]) for t in tasks])
    self._n_components_waypoints[1, 1] = np.argmin(np.median(b, axis=1)) + 1

_ORIG_BG = L.LOCAT.background_pdf

def background_pdf_par(self, n_comp=None, reps=10, weights_transform=None, force_refresh=False):
    # same as Locat's background_pdf; the repeated fits run in parallel with their sequential seed positions
    if (self._background_pdf is not None) and not force_refresh:
        return self._background_pdf
    import wgmm_patch
    if n_comp is None:
        if self._n_components_waypoints is None:
            self.background_n_components_init(weights_transform=weights_transform)
        n_comp = np.interp(np.log(self.n_cells), xp=np.log(self._n_components_waypoints[:, 0]), fp=np.log(self._n_components_waypoints[:, 1]))
        n_comp = int(np.round(np.exp(n_comp)))
    if weights_transform is not None:
        Xd = self.W_t.copy()
        for i in range(self.n_genes):
            Xd[:, i] = weights_transform(Xd[:, i])
        weights = np.asarray(Xd.sum(axis=1), dtype=self._dtype)
    else:
        weights = np.ones((self.n_cells,), dtype=self._dtype)
    weights = np.clip(weights, self._dtype.type(1e-6), np.inf).astype(self._dtype, copy=False)
    s = float(weights.sum())
    weights = (weights / s) if s > 0 else np.full_like(weights, 1.0 / len(weights))
    weights[~np.isfinite(weights)] = self._dtype.type(1.0 / len(weights))
    wn = np.asarray(weights, dtype=np.float64); wn = wn / wn.sum()
    key = (__import__("zlib").crc32(np.flatnonzero(wn > 0).astype(np.int64).tobytes()), __import__("zlib").crc32(np.round(wn, 12).tobytes()), n_comp)
    k0 = wgmm_patch._SEEN.get(key, 0)
    with _pool(self, os.environ.get("WGMM_VARIANT", "V3")) as ex:
        outs = list(ex.map(_bg_task, [(n_comp, weights, k0 + r) for r in range(reps)]))
    wgmm_patch._SEEN[key] = k0 + reps
    self._background_pdf = sum(o[1] for o in outs) / reps
    self._background_logpdf = sum(o[2] for o in outs) / reps
    self._background_gmm = outs[-1][0]
    self.estimate_null_parameters()
    return self._background_pdf

def apply():
    L.LOCAT.background_pdf = background_pdf_par
    L.LOCAT.estimate_null_parameters = estimate_null_parameters_par
    L.LOCAT.background_n_components_init = background_n_components_init_par
