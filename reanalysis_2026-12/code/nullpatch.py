# Sturdier concentration null curve: more pseudo-genes, more prevalence levels, robust location/scale
import os, numpy as np
from tqdm import tqdm
import locat.locat as L

N_REPS = int(os.environ.get("NULL_REPS", 200))
N_LEVELS = int(os.environ.get("NULL_LEVELS", 12))

def estimate_null_parameters_robust(self, fractions=None, n_reps=None):
    # same pseudo-gene construction and statistic as Locat; median and MAD-based scale instead of mean and SD
    n_reps = n_reps or N_REPS
    if fractions is None:
        fractions = 10 ** np.linspace(np.log10(10 / self.n_cells), 0, N_LEVELS)
    f0 = self.background_pdf()
    scores = []
    for frac in tqdm(fractions, desc="null curve (robust)", disable=self._disable_progress_info):
        n_pos = min(max(5, int(round(frac * self.n_cells))), self.n_cells - 1)
        vals = []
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
            g1 = self.signal_gmm(weights=gp, n_comp=n_comp)
            i1 = gp > 0
            lt = L.ltst_score_func(f0[i1], g1.pdf(self._embedding[i1, :]), float(np.mean(i1)))
            w = gp[i1] / gp[i1].sum()
            vals.append(float(np.dot(w, lt)))
        v = np.asarray(vals)
        med = float(np.median(v)); mad = float(1.4826 * np.median(np.abs(v - med)) + 1e-9)
        scores.append([frac, med, mad])
    sc = np.asarray(scores)
    self._null_distribution = L.LOCATNullDistribution.from_estimates(p=sc[:, 0], means=sc[:, 1], stds=sc[:, 2])

def apply():
    L.LOCAT.estimate_null_parameters = estimate_null_parameters_robust
