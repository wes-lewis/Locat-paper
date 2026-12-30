#!/bin/bash
cd ~/locat_reeval
for p in $(pgrep -f "python rerun.py kang_stim"); do tr "\0" "\n" < /proc/$p/environ | grep -q "^TAG=_s15$" && kill $p && echo killed s15 $p; done
. .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=3
FIX_RIK=1 TAG=_cf nohup python rerun.py dermis > out/log_dermis_cf.txt 2>&1 < /dev/null &
TAG=_cf nohup python rerun.py kang_ctrl > out/log_kang_ctrl_cf.txt 2>&1 < /dev/null &
TAG=_cf nohup python rerun.py kang_stim > out/log_kang_stim_cf.txt 2>&1 < /dev/null &
