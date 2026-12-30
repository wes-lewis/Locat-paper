#!/bin/bash
# rerun benchmark Locat (with cross-fit p saved) for the given datasets
cd ~/locat_reeval
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
for d in "$@"; do [ -s out/bench/$d/locat.csv ] || .venv_methods/bin/python bench.py $d locat; done
echo QUEUE_DONE locat2 "$@"
