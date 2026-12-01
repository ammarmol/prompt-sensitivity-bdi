# Prompt sensitivity of LLM-based BDI-II scoring

Code, prompts and per-variant scores for *Same Patient, Different Score*.

## Layout

Run the scripts from the repository root, for example

```bash
sbatch run_experiment.sh experiments/config_llama.yaml
python experiments/compute_metrics.py
```

- `data/conversations/` transcripts (`interactions_run1.json` is the corpus of the paper).
- `data/ground_truth/` eRisk 2026 gold profiles. Not redistributed, request them from the eRisk organizers.
- `experiments/` scoring (`evaluate.py`) and analysis (`compute_metrics.py`).
- `results/main/` per-variant predictions of the main run with every completion. The summary `results/summary_metrics.json` is not distributed, because it contains per-persona gold totals and errors; it is regenerated with `python experiments/compute_metrics.py` once the gold profiles are in `data/ground_truth/`.
- `paper/`, `paper_assets/` table and figure generation.

Persona identifiers. The `LLM` field of the transcripts is the index of the official eRisk adapter (`patient-00` … `patient-19`). The eRisk persona id is `LLM + 1` (`patient_id` in the gold file). The official id is also stored in every file, as `patient_id` in the transcripts, `erisk_patient_id` in the per-variant results and `erisk_patient_ids` in each `manifest.json`. The field `persona_id` of the results keeps the `LLM` index. The full correspondence is in `data/persona_ids.csv`.

| LLM | patient_id | name | | LLM | patient_id | name |
|---|---|---|---|---|---|---|
| 0 | 1 | Aisha | | 10 | 11 | James |
| 1 | 2 | Alex | | 11 | 12 | Javier |
| 2 | 3 | Amara | | 12 | 13 | Laura |
| 3 | 4 | Amir | | 13 | 14 | Linda |
| 4 | 5 | Carlos | | 14 | 15 | Marco |
| 5 | 6 | Daniel | | 15 | 16 | Maria |
| 6 | 7 | Elena | | 16 | 17 | Maya |
| 7 | 8 | Emma | | 17 | 18 | Noah |
| 8 | 9 | Ethan | | 18 | 19 | Priya |
| 9 | 10 | Gabriel | | 19 | 20 | Sofia |

The agent that produced the transcripts addressed every persona as "assistant", so the transcripts never contain the persona's name.

## Control experiments

All of them use the system prompt of the paper. The main results are those of `results/main/`; the per-variant results of the control experiments below (`results/<experiment>/<family>/`) are archived on Zenodo because of their size (https://doi.org/10.5281/zenodo.24715228). Unzip `results.zip` in the repository root to restore them. Their summaries (`results/summaries/`) are not distributed and are regenerated with the commands below.

| Experiment | What changes with respect to the main run | Paper |
|---|---|---|
| `greedy`, `temp_0.2`, `temp_0.5` | Same 200 variants under greedy decoding and at temperatures 0.2 and 0.5 (seed 0) | Table 4 |
| `batch1_rep1`, `batch1_rep2` | 20 variants (both descriptor orders, ten symptom orders, anonymous name), greedy, batch size 1, run twice | Table 3 (serving stack) |
| `no_zero_rule` | Without the sentence "If evidence is ambiguous or insufficient, assign 0." | Table 7 |
| `fixed_prompt` | Baseline prompt sampled 120 times per persona (40 sets of three completions) | Table 10 |
| `new_variants` | 40 new variants: symptom orders with seeds 101-110, names Gabriel and James, both descriptor orders | Table 11 |
| `external_run2` | Same 200 variants on `interactions_run2.json`, the transcripts of our second eRisk 2026 system (same personas) | Table C.6 |

Settings of each experiment are in `experiments/experiments.yaml`. The main run uses no fixed seed; the controls use seed 0, and a regenerated prompt uses the next seed.

```bash
bash submit.sh greedy                 # or no argument for all experiments (SLURM)
python experiments/compute_metrics.py --results_dir results/greedy \
       --output_file results/summaries/greedy.json
python experiments/compute_metrics.py --results_dir results/external_run2 \
       --output_file results/summaries/external_run2.json \
       --transcripts data/conversations/interactions_run2.json
python experiments/serving_stack.py            # serving-stack control
python experiments/zero_rule_ablation.py       # paired change of the bias without the rule
python experiments/fixed_prompt_control.py     # fixed prompt at equal budget
python experiments/new_variants_check.py       # agreement on new variants
python paper/latex_tables.py --outdir paper_assets   # tables and figures of the paper
```

Two corrections were made to the released code. The per-symptom median of a variant with two valid completions is now rounded half up, as stated in the paper (`evaluate.py`); `experiments/recompute_half_up.py` applied this rule to the stored completions without generating new outputs. `compute_metrics.py` no longer stops at start-up because of a missing module docstring.
