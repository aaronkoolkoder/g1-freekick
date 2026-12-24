#!/bin/bash
# Each configuration runs in its own process; results go to docs/data/sim_throughput.jsonl
mkdir -p docs/data; out=docs/data/sim_throughput.jsonl; : > $out
run() { python scripts/bench_sim.py "$@" | grep '^{' >> $out; }
for n in 4096 8192 12288 2048 1024; do run --num-envs $n; done
run --num-envs 4096 --substeps 2
run --num-envs 4096 --iterations 5
QD_PERFDISPATCH_FORCE= run --num-envs 4096  # Genesis picks the solver itself
