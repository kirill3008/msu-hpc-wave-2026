#!/bin/bash
set -euo pipefail
job=${1:?Slurm job number required}
[[ "$job" =~ ^[0-9]+$ ]]
ssh -o BatchMode=yes -o UpdateHostKeys=no starling \
 "cd wave-variant1-starling && test -f results/starling-four-$job/COMPLETE && tar -czf - results/starling-four-$job" \
 > "/tmp/starling-four-$job.tar.gz"
tar -xzf "/tmp/starling-four-$job.tar.gz"
python3 experiments/starling-four/analyze.py "results/starling-four-$job"
