#!/bin/bash
# Runs evaluations as a Slurm array, one task per line of RUNS below.
#   sbatch scripts/benchmark.sbatch            # every run, in parallel
#   sbatch --array=2 scripts/benchmark.sbatch  # only the third one
#SBATCH --job-name=precip-benchmark
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00

RUNS=(
  "--config configs/france.yaml --start 2025-07-02 --end 2026-06-30 --output_dir outputs/france_year"
  "--config configs/france.yaml --start 2025-07-02 --end 2025-09-30 --output_dir outputs/france_summer"
  "--config configs/france.yaml --start 2025-12-01 --end 2026-02-28 --output_dir outputs/france_winter"
  "--config configs/conus.yaml --start 2025-07-02 --end 2026-06-30 --output_dir outputs/conus_year"
  "--config configs/conus.yaml --start 2025-07-02 --end 2025-09-30 --output_dir outputs/conus_summer"
  "--config configs/conus.yaml --start 2025-12-01 --end 2026-02-28 --output_dir outputs/conus_winter"
)

FORECASTS="--forecasts aifs_ens ifs_ens gefs weathernext2"

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
uv run python scripts/evaluate.py ${RUNS[$SLURM_ARRAY_TASK_ID]} $FORECASTS --workers "$SLURM_CPUS_PER_TASK"
