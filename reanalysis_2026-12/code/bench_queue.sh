#!/bin/bash
# chain of fast methods for one dataset
d=$1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=3
for m in gini wilcoxon hotspot haystack spectralrh; do
  [ -s out/bench/$d/$m.csv ] || .venv_methods/bin/python bench.py $d $m
done
[ -s out/bench/$d/gspa.csv ] || CUDA_VISIBLE_DEVICES="" .venv_gspa/bin/python bench_ext.py $d gspa
echo CHAIN_DONE $d
