#!/bin/bash
# stable Locat on all benchmark datasets, then evaluation and figures
cd ~/locat_reeval
export WGMM_COV=diag WGMM_NINITS=3 SETUP_WORKERS=16 SCAN_WORKERS=16 OMP_NUM_THREADS=4
for d in pbmc3k kang_ctrl kang_stim dermis; do
  [ -s out/bench/$d/locat_stable.csv ] || .venv_methods/bin/python bench_stable.py $d 2>&1 | grep -a -E "locat_stable|Error|Traceback"
done
.venv_methods/bin/python eval_stable.py pbmc3k kang_ctrl kang_stim dermis 2>&1 | grep -a -v -i -E "warn|adjacency|AnnData\("
echo STABLE_DONE
