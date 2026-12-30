#!/bin/bash
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
d=$1
TAGV=_fix python check_wgmm.py $d V0 400 2>&1 | grep -a -E "genes, total|Error"
for v in V1 V2; do WGMM_SEED=13 TAGV=_fix python check_wgmm.py $d $v 400 2>&1 | grep -a -E "genes, total|Error"; done
for s in 13 14 15; do WGMM_SEED=$s TAGV=_fix_s$s python check_wgmm.py $d V3 400 2>&1 | grep -a -E "genes, total|Error"; done
echo SEEDS2_DONE $d
