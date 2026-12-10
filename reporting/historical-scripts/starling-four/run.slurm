#!/bin/bash
#SBATCH --job-name=wave_four
#SBATCH --partition=high
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --threads-per-core=2
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=results/starling-four-%j.out
#SBATCH --error=results/starling-four-%j.err
set -euo pipefail
source /etc/profile.d/modules.sh
module unload mpi/mpich/4.3.0
module load mpi/mpich/4.3.0
cd "${SLURM_SUBMIT_DIR:?}"
python3 experiments/starling-four/benchmark.py starling four "results/starling-four-${SLURM_JOB_ID}"
