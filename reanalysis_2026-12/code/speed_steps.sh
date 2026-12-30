#!/bin/bash
# cumulative speed steps on one dataset (run sequentially for comparable timing)
cd ~/locat_reeval; . .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
d=$1
python speed_compare.py $d fast_v3 300 2>&1 | grep -a -E "projected|Error|Traceback"
WGMM_COV=diag WGMM_NINITS=3 python speed_compare.py $d fast_v3_null_sturdy 300 2>&1 | grep -a -E "projected|Error|Traceback"
echo STEPS_DONE $d
