"""Ablation of the "ambiguous -> 0" rule.

Compares the main run (results/summary_metrics.json) with the run without the sentence
"If evidence is ambiguous or insufficient, assign 0." (results_revision/summaries/no_zero_rule.json),
both produced by compute_metrics.py on the same 200 variants x 20 personas x 8 models.
For the bias and the number of items scored 0 it reports the paired change (no rule - rule),
averaged over personas, with a 95% persona-bootstrap interval (personas resampled with
replacement, the same personas in both runs).

Usage:
  python experiments/zero_rule_ablation.py
"""
import argparse
import json
from pathlib import Path

import numpy as np


def paired_change(a: dict, b: dict, field: str, n_boot: int, seed: int):
    pids = sorted(set(a) & set(b))
    d = np.array([b[p][field] - a[p][field] for p in pids], float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_personas": len(pids), "n_personas_increase": int((d > 0).sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", default="results/summary_metrics.json")
    p.add_argument("--ablation", default="results_revision/summaries/no_zero_rule.json")
    p.add_argument("--out", default="results_revision/summaries/zero_rule_ablation.json")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    A = json.loads(Path(args.main).read_text(encoding="utf-8"))
    B = json.loads(Path(args.ablation).read_text(encoding="utf-8"))
    res = {}
    for m in (k for k in A if not k.startswith("_")):
        pa, pb = A[m]["zero_coverage"]["per_persona"], B[m]["zero_coverage"]["per_persona"]
        res[m] = {"bias_change": paired_change(pa, pb, "err", args.n_boot, args.seed),
                  "zero_items_change": paired_change(pa, pb, "zero_items", args.n_boot, args.seed)}
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    for m, r in res.items():
        b, z = r["bias_change"], r["zero_items_change"]
        print(f"{m:<24} bias {b['mean']:+6.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] ({b['n_personas_increase']}/20 up)  "
              f"zeros {z['mean']:+6.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}]")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
