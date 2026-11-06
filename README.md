# Prompt sensitivity of LLM-based BDI-II scoring

Code, prompts and per-variant scores for *Same Patient, Different Score*.

## Layout

| Folder | Content |
|---|---|
| `version_inicial/` | Snapshot of the submitted version (code, results, manuscript). Kept unchanged. |
| `version_revision/` | Revised version, with the control experiments. |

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

Persona identifiers. The `LLM` field of the transcripts is the index of the official eRisk adapter (`patient-00` … `patient-19`). The eRisk persona id is `LLM + 1` (`patient_id` in the gold file). In `version_revision/` the official id is also stored in every file, as `patient_id` in the transcripts, `erisk_patient_id` in the per-variant results and `erisk_patient_ids` in each `manifest.json`. The field `persona_id` of the results keeps the `LLM` index. The full correspondence is in `version_revision/data/persona_ids.csv`.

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
