#!/bin/bash
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
d=$1
for v in V0 V1 V2 V3; do python check_wgmm.py $d $v 400 2>&1 | grep -a -E "genes, total|Error|Traceback"; done
cp out/wgmm_check/${d}_V0.csv out/wgmm_check/${d}_V0first.csv
python check_wgmm.py $d V0 400 2>&1 | grep -a -E "genes, total|Error"
echo CHECK_DONE $d
