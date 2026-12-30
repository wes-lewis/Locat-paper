#!/bin/bash
cd ~/locat_reeval
what=$1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=3
for d in pbmc3k kang_ctrl kang_stim dermis; do
  if [ "$what" = gspa ]; then [ -s out/bench/$d/gspa.csv ] || .venv_gspa/bin/python bench_ext.py $d gspa; fi
  if [ "$what" = locat ]; then [ -s out/bench/$d/locat.csv ] || .venv_methods/bin/python bench.py $d locat; fi
done
echo QUEUE_DONE $what
