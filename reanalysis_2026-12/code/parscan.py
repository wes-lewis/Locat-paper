# Parallel gene scan for Locat: setup once in the parent, scan gene chunks in spawned worker processes
import os, copy, pickle, numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

CACHE_DIR = os.path.expanduser("~/locat_reeval/.jax_cache")

def enable_jax_cache():
    import jax
    jax.config.update("jax_compilation_cache_dir", CACHE_DIR)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

def _init_worker(variant, threads):
    enable_jax_cache()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(threads)
    import rerun  # cross-fit depletion patch
    import fastpatch; fastpatch.apply()
    if variant:
        import wgmm_patch; wgmm_patch.apply(variant)

def _scan_chunk(blob, scan_kwargs):
    m = pickle.loads(blob)
    return m.gmm_scan(**scan_kwargs)

def limit_worker_threads(threads=1):
    # inherited by spawned workers: one thread each for XLA (JAX) and BLAS, so workers do not oversubscribe cores
    os.environ["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(threads)

def parallel_gmm_scan(m, genes, scan_kwargs, n_workers=8, threads=1, variant="V3", chunk_size=None):
    """m: LOCAT with background_pdf() already computed in this process. Returns {gene: LocatResult} in input order."""
    a = m._adata
    names = list(a.var_names)
    genes = list(genes) if genes is not None else names
    chunk_size = chunk_size or int(np.ceil(len(genes) / n_workers))  # one chunk per worker
    chunks = [genes[i:i + chunk_size] for i in range(0, len(genes), chunk_size)]
    m._X = None  # do not ship the cached dense matrix
    blobs = []
    for ch in chunks:
        sub = copy.copy(m)
        sub._adata = a[:, ch].copy()
        sub._X = None
        sub.n_genes = sub._adata.n_vars
        blobs.append(pickle.dumps(sub, protocol=pickle.HIGHEST_PROTOCOL))
    kw = dict(scan_kwargs); kw.pop("genes", None)
    out = {}
    saved = {k: os.environ.get(k) for k in ("XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
    limit_worker_threads(threads)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(variant, threads)) as ex:
        for res in ex.map(_scan_chunk, blobs, [kw] * len(blobs)):
            out.update(res)
    for k, v in saved.items():
        if v is None: os.environ.pop(k, None)
        else: os.environ[k] = v
    return {g: out[g] for g in genes if g in out}
