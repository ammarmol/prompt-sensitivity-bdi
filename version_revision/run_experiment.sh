#!/bin/bash
#SBATCH --job-name=bdi-consistency
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --gres=gpu:4
#SBATCH --output="slurm-out/%A.out"
#SBATCH --error="slurm-out/%A.err"

# Load your CUDA and conda environment here, e.g.
# module load cuda
source activate bdi_consistency

echo "========================================"
echo "  BDI-II Scoring Consistency Experiment"
echo "  Started: $(date)"
echo "  Node: $(hostname)"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "========================================"

# Run evaluation
# ${1}: family config (e.g. config_llama.yaml). ${2} (optional): control experiment
# from experiments/experiments_revision.yaml (e.g. greedy).
python experiments/evaluate.py --config ${1} ${2:+--experiment ${2}}
echo "  Finished: $(date)"

# Compute metrics
# echo ""
# echo "========================================"
# echo "  Computing metrics..."
# echo "========================================"
# python experiments/metrics.py

# echo ""
# echo "========================================"
# echo "  Finished: $(date)"
# echo "========================================"