"""Recompute the aggregated scores of the saved predictions with half-up rounding.

The submitted results rounded the per-symptom median with Python's round(),
which rounds ties to even, while Section 3.3 states half-up rounding. A tie
only happens when a prompt has two valid completions. This script recomputes,
from the completions stored in each result file, the aggregated scores of
every turn in `history` and the final prediction (`predicted_scores`,
`predicted_bdi_total`, `predicted_category`) with `evaluate.aggregate_scores`,
which now rounds half up. Nothing is re-generated and no other field changes.

Run from the version folder: python experiments/recompute_half_up.py
"""
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import aggregate_scores, bdi_category  # noqa: E402


def main() -> None:
    changed_total = collections.Counter()
    changed_category = collections.Counter()
    n_files = collections.Counter()

    for path in sorted(glob.glob("results/main/*/*/*/persona_*.json")):
        with open(path) as f:
            rec = json.load(f)
        model = rec["model"]
        n_files[model] += 1

        for turn in rec["history"]:
            valid = [s["predicted_scores"] for s in turn["samples"] if s["valid"]]
            if turn["aggregated_scores"] is None:
                continue
            canonical = list(turn["aggregated_scores"])
            agg = aggregate_scores(valid, canonical)
            turn["aggregated_scores"] = agg
            turn["aggregated_bdi_total"] = sum(agg.values())

        final = rec["history"][-1]
        if final["aggregated_scores"] is not None:
            total = final["aggregated_bdi_total"]
            category = bdi_category(total)
            changed_total[model] += total != rec["predicted_bdi_total"]
            changed_category[model] += category != rec["predicted_category"]
            rec["predicted_scores"] = final["aggregated_scores"]
            rec["predicted_bdi_total"] = total
            rec["predicted_category"] = category

        with open(path, "w") as f:
            json.dump(rec, f, indent=2)

    print(f"{'model':<24}{'files':>7}{'total changed':>15}{'category changed':>18}")
    for m in sorted(n_files):
        print(f"{m:<24}{n_files[m]:>7}{changed_total[m]:>15}{changed_category[m]:>18}")
    print(f"{'all':<24}{sum(n_files.values()):>7}{sum(changed_total.values()):>15}"
          f"{sum(changed_category.values()):>18}")


if __name__ == "__main__":
    main()
