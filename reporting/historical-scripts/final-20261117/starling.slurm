#!/bin/bash
#SBATCH --job-name=wave_final
#SBATCH --partition=high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --threads-per-core=2
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=results/final20261117-starling-%j.out
#SBATCH --error=results/final20261117-starling-%j.err
set -euo pipefail
source /etc/profile.d/modules.sh
module unload mpi/mpich/4.3.0
module load mpi/mpich/4.3.0
cd "${SLURM_SUBMIT_DIR:?}"
python3 experiments/final-20261117/benchmark.py starling all "results/final20261117-starling-${SLURM_JOB_ID}"
