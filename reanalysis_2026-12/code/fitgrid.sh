#!/bin/bash
# fit-setting grid: each config x 2 seeds on one dataset
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
d=$1; NG=${2:-400}
run(){ tag=$1; shift; for s in 13 14; do env "$@" WGMM_SEED=$s TAGV=${tag}_s$s python check_fits.py $d $NG 2>&1 | grep -a -E "genes in|Error|Traceback"; done; }
run base
run pi_equal WGMM_PI=equal
run pi_kmeans WGMM_PI=kmeans
run reg1e-3 WGMM_REG=1e-3
run reg1e-2 WGMM_REG=1e-2
run diag WGMM_COV=diag
run rtol1e-9 WGMM_RTOL=1e-9 WGMM_MAXIT=2000
echo GRID_DONE $d
