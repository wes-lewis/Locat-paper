# Drop-in replacements for locat.wgmms.wgmm with switchable fit settings (env vars), for diagnostics
#   WGMM_SEED   base seed (deterministic k-means++ and mixing-weight draws)
#   WGMM_PI     random (Locat default) | equal | kmeans (proportions of cells nearest each k-means++ center)
#   WGMM_REG    override reg_covar (float); unset = Locat's value
#   WGMM_COV    full (default) | diag
#   WGMM_NINITS number of starts (default 1)
#   WGMM_RTOL   EM relative-change tolerance (default 1e-6), WGMM_MAXIT max iterations (default 500)
# Variants V1/V2/V3 as before: V3 = expressing cells only + padding + weighted loss
import os, zlib
from functools import partial
import numpy as np
import jax, jax.numpy as jnp
from sklearn.cluster import kmeans_plusplus
from tensorflow_probability.substrates import jax as tfp
import locat.wgmms as W

jaxd = tfp.distributions
BASE_SEED = [int(os.environ.get("WGMM_SEED", 13))]
NINITS = int(os.environ.get("WGMM_NINITS", 1))
PI_MODE = os.environ.get("WGMM_PI", "random")
REG = os.environ.get("WGMM_REG")
DIAG = os.environ.get("WGMM_COV", "full") == "diag"
RTOL = float(os.environ.get("WGMM_RTOL", "1e-6"))
MAXIT = int(os.environ.get("WGMM_MAXIT", "500"))
_SEEN = {}
FORCE_K = [None]  # set to fix the repeat index of the next fit (used by parallel setup)
LAST_ITERS = [None]

def _init_seed(raw_weights, n_components):
    # per-fit seed from base seed + hash of weights + K; repeated identical fits get successive seeds
    w = np.asarray(raw_weights, dtype=np.float64)
    key = (zlib.crc32(np.flatnonzero(w > 0).astype(np.int64).tobytes()), zlib.crc32(np.round(w, 12).tobytes()), n_components)
    k = _SEEN.get(key, 0) if FORCE_K[0] is None else FORCE_K[0]
    _SEEN[key] = max(_SEEN.get(key, 0), k + 1)
    return (BASE_SEED[0] * 1_000_003 + key[0] + 31 * key[1] + 7919 * n_components + 104729 * k) % (2**31 - 1)

@jax.jit
def weighted_loss(X, pi, mu, sigma, membership_weight, sample_weights):
    lp = jaxd.MultivariateNormalTriL(loc=mu, scale_tril=jnp.linalg.cholesky(sigma)).log_prob(X[:, None, ...])
    term = membership_weight * (jnp.log(pi) + lp - jnp.log(jnp.clip(membership_weight, a_min=jnp.finfo(np.float64).eps)))
    return jnp.sum(term * sample_weights[:, None])

@partial(jax.jit, static_argnums=(5, 6, 7, 8, 9, 10, 11))
def train_em_weighted(X, sample_weights, mu_init, sigma_init, pi_init, n_components,
                      n_inits=1, reg_covar=0.0, rtol=1e-6, max_iter=500, weighted=True, diag=False):
    # Locat's EM with optional weighted convergence loss and diagonal covariances; returns iterations used
    # each start iterates until it converges on its own; converged starts are frozen (Locat stopped all at the first)
    def cond_fn(state):
        i, thetas, loss, loss_diff = state
        return jnp.any((i < max_iter) & (loss_diff > rtol))

    @jax.vmap
    def one_step(state):
        i, (pi, mu, sigma), loss, loss_diff = state
        running = (i < max_iter) & (loss_diff > rtol)
        mw = W.e_step(X, pi, mu, sigma)
        pi_u, mu_u, sigma_u = W.weighted_m_step(X, mw, sample_weights, reg_covar)
        if diag:
            sigma_u = jnp.eye(X.shape[-1])[None] * jnp.diagonal(sigma_u, axis1=-2, axis2=-1)[..., None, :]
        loss_u = weighted_loss(X, pi_u, mu_u, sigma_u, mw, sample_weights) if weighted else W.compute_loss(X, pi_u, mu_u, sigma_u, mw)
        keep = lambda new, old: jnp.where(running, new, old)
        return (i + running.astype(i.dtype), (keep(pi_u, pi), keep(mu_u, mu), keep(sigma_u, sigma)),
                keep(loss_u, loss), keep(jnp.abs((loss_u / loss) - 1.), loss_diff))

    init_val = (jnp.zeros([n_inits], jnp.int32), (pi_init, mu_init, sigma_init),
                -jnp.ones([n_inits]) * jnp.inf, jnp.ones([n_inits]) * jnp.inf)
    iters, (pi_e, mu_e, sigma_e), loss, _ = jax.lax.while_loop(cond_fn, one_step, init_val)
    j = jnp.argmax(loss)
    pb, mb, sb = jax.tree.map(lambda x: x[j], (pi_e, mu_e, sigma_e))
    return pb, mb, sb, iters

def _inits(X, w, n_c, seed, n_inits):
    mus, pis = [], []
    rng = np.random.default_rng(seed)
    for i in range(n_inits):
        mu = kmeans_plusplus(np.asarray(X), n_clusters=n_c, sample_weight=np.asarray(w), random_state=int(seed) + 17 * i)[0]
        if PI_MODE == "equal":
            pi = np.full(n_c, 1.0 / n_c)
        elif PI_MODE == "kmeans":
            lab = np.argmin(((np.asarray(X)[:, None, :] - mu[None]) ** 2).sum(-1), axis=1)
            pi = np.bincount(lab, weights=np.asarray(w), minlength=n_c) + 1e-6
            pi = pi / pi.sum()
        else:  # random, as in Locat (uniform draws, normalized)
            pi = rng.uniform(size=n_c); pi = pi / pi.sum()
        mus.append(mu); pis.append(pi)
    sig = jnp.tile(jnp.eye(X.shape[-1])[None, None, ...], (n_inits, n_c, 1, 1))
    return jnp.array(np.stack(mus)), sig, jnp.array(np.stack(pis))

def _bucket(n):
    return int(max(64, 2 ** int(np.ceil(np.log2(max(n, 1))))))

def make_wgmm(variant):
    def wgmm(X, raw_weights, n_components, n_inits=1, reg_covar=0.0):
        reg = float(REG) if REG is not None else reg_covar
        X = np.asarray(X); w = np.asarray(raw_weights, dtype=np.float64); w = w / np.sum(w)
        seed = _init_seed(w, n_components)
        weighted = variant in ("V2", "V3")
        if variant == "V3":
            keep = w > 0
            X, w = X[keep], w[keep]
        mu0, s0, pi0 = _inits(X, w, n_components, seed, NINITS)
        if variant == "V3":
            B = _bucket(len(w)); pad = B - len(w)
            if pad > 0:
                X = np.vstack([X, np.repeat(X[:1], pad, axis=0)]); w = np.concatenate([w, np.zeros(pad)])
        out = train_em_weighted(jnp.asarray(X), jnp.asarray(w), mu0, s0, pi0, n_components, NINITS, reg, RTOL, MAXIT, weighted, DIAG)
        LAST_ITERS[0] = int(np.max(np.asarray(out[3])))
        return out
    return wgmm

def apply(variant):
    import locat.locat as L
    if variant != "V0":
        L.wgmm = make_wgmm(variant)
