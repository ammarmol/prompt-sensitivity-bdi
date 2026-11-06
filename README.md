# Prompt sensitivity of LLM-based BDI-II scoring

Code, prompts and per-variant scores for *Same Patient, Different Score*.

## Layout

| Folder | Content |
|---|---|
| `version_inicial/` | Snapshot of the submitted version (code, results, manuscript). Kept unchanged. |
| `version_revision/` | Revised version, with the control experiments. |
| `KBS/` | Reviews, response to reviewers and revision plan. |
| `shared_task/` | Code of our eRisk 2026 participation that produced the transcripts. |

Each version is self-contained. Run the scripts from inside the version folder, for example

```bash
cd version_revision
sbatch run_experiment.sh experiments/config_llama.yaml
python experiments/compute_metrics.py
```

Inside each version

- `data/conversations/` transcripts (`interactions_run1.json` is the corpus of the paper).
- `data/ground_truth/` eRisk 2026 gold profiles. Not redistributed, request them from the eRisk organizers.
- `experiments/` scoring (`evaluate.py`) and analysis (`compute_metrics.py`).
- `results/` per-variant predictions with every completion, and `summary_metrics.json`.
- `paper/`, `paper_assets/` table and figure generation.
- `manuscript/` LaTeX source.

Persona identifiers. The `LLM` field of the transcripts is the index of the official eRisk adapter (`patient-00` … `patient-19`). The eRisk persona id is `LLM + 1` (`patient_id` in the gold file).
