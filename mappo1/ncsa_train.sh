#!/bin/bash
# Submit from the mappo1 directory on the Illinois Campus Cluster:
#   sbatch ncsa_train.sh
# Pass training options to main.py after the script name, for example:
#   sbatch ncsa_train.sh --episodes 500 --n-uavs 6 --n-sensors 50 --checkpoint-every 25
# Resume with the same environment options used for the original run:
#   sbatch ncsa_train.sh --resume training_results/pair_policy_mlp/run/checkpoints/episode_000025.pt
# Use a Python environment containing the project dependencies:
#   sbatch --export=ALL,PYTHON_BIN=/path/to/python ncsa_train.sh
# Account, partition, memory, CPUs, and wall time can be overridden with sbatch options.
# Checkpoints, metrics, and plots are saved under training_results by default.
# The trainer uses CPU, so this job does not reserve a GPU.
#SBATCH --account=dtiwari2-ic
#SBATCH --partition=IllinoisComputes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --job-name=uav-train
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the mappo1 directory}"

if [[ ! -f main.py ]]; then
    echo "ERROR: main.py not found in $SLURM_SUBMIT_DIR. Submit from mappo1." >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$SLURM_SUBMIT_DIR/../../.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable not found or not executable: $PYTHON_BIN" >&2
    echo "Set PYTHON_BIN to a cluster Python environment containing the project dependencies." >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1

echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: ${SLURM_JOB_NODELIST:-unknown}"
echo "Working directory: $SLURM_SUBMIT_DIR"
printf 'Launching:'
printf ' %q' "$PYTHON_BIN" main.py --mode train "$@"
printf '\n'

exec srun --nodes=1 --ntasks=1 "$PYTHON_BIN" main.py --mode train "$@"
