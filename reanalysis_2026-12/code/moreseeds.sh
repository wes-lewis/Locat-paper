#!/bin/bash
# extra seeds for best-of-k emulation (current settings, and diagonal covariance)
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
d=$1
for s in 15 16 17 18; do WGMM_SEED=$s TAGV=base_s$s python check_fits.py $d 400 2>&1 | grep -a -E "genes in|Error"; done
for s in 15 16 17 18; do WGMM_COV=diag WGMM_SEED=$s TAGV=diag_s$s python check_fits.py $d 400 2>&1 | grep -a -E "genes in|Error"; done
echo MORE_DONE $d
