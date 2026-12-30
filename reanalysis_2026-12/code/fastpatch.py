# Exact, faster replacements for Locat helpers that build cells x cells distance matrices
import numpy as np
from scipy.spatial import cKDTree
import locat.locat as L

def _min_dist_fast(self):
    # mean over cells of the distance to the nearest cell at nonzero distance (same as Locat's dense version)
    if self._min_dist is None:
        X = self._embedding
        tree = cKDTree(X)
        k = 2
        while True:
            d, _ = tree.query(X, k=min(k, X.shape[0]))
            d = np.where(d > 0, d, np.inf)
            nn = d.min(axis=1)
            if np.all(np.isfinite(nn)) or k >= X.shape[0]:
                break
            k *= 2  # some cells have several exact duplicates; look further
        nn[~np.isfinite(nn)] = np.nan
        self._min_dist = float(np.nanmean(nn))
    return self._min_dist

def _auto_n_effective_weights_fast(self, weights=None, min_dist_cutoff=None):
    # same output as Locat: expressing cells with another expressing cell closer than cutoff get weight 1
    if min_dist_cutoff is None:
        min_dist_cutoff = self.min_dist * 3
    rweights = np.zeros(shape=(self.n_cells,))
    wg0 = (rweights == 0) if weights is None else (np.asarray(weights) > 0)
    m = int(np.sum(wg0))
    if m > 5:
        Xs = self._embedding[wg0]
        d, _ = cKDTree(Xs).query(Xs, k=2)  # nearest other expressing cell (self is at distance 0)
        rweights[wg0] = (d[:, 1] < min_dist_cutoff).astype(float)
        return rweights
    return None

ORIG = {"min_dist": L.LOCAT.min_dist, "auto": L.LOCAT._auto_n_effective_weights}

def apply():
    L.LOCAT.min_dist = property(_min_dist_fast)
    L.LOCAT._auto_n_effective_weights = _auto_n_effective_weights_fast
