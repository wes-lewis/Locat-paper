#!/bin/bash
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
d=$1
for s in 14 15; do WGMM_SEED=$s TAGV=_s$s python check_wgmm.py $d V3 400 2>&1 | grep -a -E "genes, total|Error"; done
echo SEEDS_DONE $d
