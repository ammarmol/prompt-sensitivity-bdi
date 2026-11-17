#!/bin/bash
# Submit the control experiments. One SLURM job per
# experiment and model family. Run from version_revision/:  bash submit_revision.sh [exp ...]
# Without arguments it submits all experiments. Results: results_revision/<exp>/<family>/.
# batch1_rep2 waits for batch1_rep1 of the same family so both use the node in the same way.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p slurm-out

EXPERIMENTS=("$@")
if [ ${#EXPERIMENTS[@]} -eq 0 ]; then
  EXPERIMENTS=(greedy temp_0.2 temp_0.5 no_zero_rule fixed_prompt new_variants external_run2 batch1_rep1 batch1_rep2)
fi

declare -A REP1
for exp in "${EXPERIMENTS[@]}"; do
  for family in gemma llama qwen; do
    dep=()
    if [ "$exp" = "batch1_rep2" ] && [ -n "${REP1[$family]:-}" ]; then
      dep=(--dependency=afterok:${REP1[$family]})
    fi
    jid=$(sbatch --parsable "${dep[@]}" --job-name="bdi-${exp}-${family}" \
          run_experiment.sh "config_${family}.yaml" "$exp")
    echo "submitted ${exp} / ${family}: job ${jid}"
    [ "$exp" = "batch1_rep1" ] && REP1[$family]=$jid
  done
done
