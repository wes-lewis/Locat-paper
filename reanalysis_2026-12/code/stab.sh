#!/bin/bash
# seed stability for candidate configurations (2 seeds each)
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
d=$1
run(){ tag=$1; shift; for s in 13 14; do env "$@" WGMM_SEED=$s TAGV=${tag}_s$s python check_fits.py $d 400 2>&1 | grep -a -E "genes in|Error|Traceback"; done; }
run fastv3
run diag_ms3 WGMM_COV=diag WGMM_NINITS=3
run diag_ms3_null WGMM_COV=diag WGMM_NINITS=3 NULL_ROBUST=1 NULL_REPS=100 NULL_LEVELS=12
echo STAB_DONE $d
