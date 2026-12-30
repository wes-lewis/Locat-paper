#!/bin/bash
cd ~/locat_reeval
export PATH=$HOME/mamba/envs/lmd/bin:$PATH R_HOME=$HOME/mamba/envs/lmd/lib/R OMP_NUM_THREADS=3
for d in kang_ctrl kang_stim dermis; do [ -s out/bench/$d/lmd.csv ] || python bench_ext.py $d lmd; done
echo QUEUE_DONE lmd
