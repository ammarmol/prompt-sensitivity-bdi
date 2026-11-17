"""Serving-stack control.

Compares, prompt by prompt, three greedy runs of the same 20 variants (2 descriptor orders x
10 symptom orders, anonymous name) x 20 personas:
  - batch1_rep1 vs batch1_rep2: two identical runs with batch size 1 (max_num_seqs = 1);
  - batch1_rep1 vs greedy: batch size 1 vs the batched run of experiment `greedy` (same prompts).
Any difference between these runs comes from the serving stack, since greedy decoding has no
sampling noise. For each pair and model it reports the share of prompts valid in both runs,
and among them the share with identical item scores, identical total and identical category,
the mean absolute difference of the total and the category disagreement (probability that the
two runs give different categories). The between-variant disagreement of each run (pairs of
variants of the same persona) is reported for comparison.

Usage:
  python experiments/serving_stack.py --root results_revision --out results_revision/summaries/serving_stack.json
"""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

CUTS = (9, 18, 29)  # eRisk cut-offs: 0-9 / 10-18 / 19-29 / 30-63


def category(total):
    return sum(total > c for c in CUTS)


def load_run(run_dir: Path, name_id: int = 0):
    """{model: {(variant, persona): (valid, scores dict, total)}} for the given name level."""
    out = defaultdict(dict)
    for path in run_dir.rglob("persona_*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        if int(d.get("name_id", -1)) != name_id:
            continue
        key = (d["prompt_version"], str(d["persona_id"]))
        valid = bool(d.get("final_valid")) and d.get("predicted_bdi_total") is not None
        out[d["model"]][key] = (valid, d.get("predicted_scores") or {},
                                float(d["predicted_bdi_total"]) if valid else None)
    return out


def compare(a: dict, b: dict):
    keys = sorted(set(a) & set(b))
    both = [k for k in keys if a[k][0] and b[k][0]]
    same_valid = np.mean([a[k][0] == b[k][0] for k in keys])
    items = np.mean([a[k][1] == b[k][1] for k in both])
    tot = np.array([a[k][2] for k in both]), np.array([b[k][2] for k in both])
    cat = np.array([category(x) for x in tot[0]]), np.array([category(x) for x in tot[1]])
    return {"n_prompts": len(keys), "n_valid_both": len(both),
            "same_validity": float(same_valid),
            "identical_items": float(items),
            "identical_total": float(np.mean(tot[0] == tot[1])),
            "category_disagreement": float(np.mean(cat[0] != cat[1])),
            "mean_abs_total_diff": float(np.mean(np.abs(tot[0] - tot[1]))),
            "max_abs_total_diff": float(np.max(np.abs(tot[0] - tot[1]))) if both else None}


def between_variant_disagreement(run: dict, keys: set):
    """Mean over personas of the share of pairs of variants with different categories."""
    by_persona = defaultdict(list)
    for (variant, pid), (valid, _, total) in run.items():
        if valid and (variant, pid) in keys:
            by_persona[pid].append(category(total))
    vals = [np.mean([x != y for x, y in combinations(c, 2)]) for c in by_persona.values() if len(c) > 1]
    return float(np.mean(vals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results_revision")
    p.add_argument("--out", default="results_revision/summaries/serving_stack.json")
    args = p.parse_args()
    root = Path(args.root)
    runs = {r: load_run(root / r) for r in ("batch1_rep1", "batch1_rep2", "greedy")}
    res = {}
    for model in sorted(runs["batch1_rep1"]):
        r1, r2, g = (runs[r][model] for r in ("batch1_rep1", "batch1_rep2", "greedy"))
        keys = set(r1)
        res[model] = {
            "rep1_vs_rep2": compare(r1, r2),
            "batch1_vs_batched": compare(r1, {k: g[k] for k in keys if k in g}),
            "between_variant_disagreement": {
                "batch1_rep1": between_variant_disagreement(r1, keys),
                "batch1_rep2": between_variant_disagreement(r2, keys),
                "greedy_batched": between_variant_disagreement(g, keys)},
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    f = lambda v: f"{100 * v:5.1f}"  # noqa: E731
    print(f"{'model':<24}{'pair':<20}{'n':>5}{'valid=':>8}{'items=':>8}{'total=':>8}{'cat!=':>7}{'MAD':>6}{'max':>5}")
    for m, r in res.items():
        for pair in ("rep1_vs_rep2", "batch1_vs_batched"):
            c = r[pair]
            print(f"{m:<24}{pair:<20}{c['n_valid_both']:>5}{f(c['same_validity']):>8}{f(c['identical_items']):>8}"
                  f"{f(c['identical_total']):>8}{f(c['category_disagreement']):>7}{c['mean_abs_total_diff']:>6.2f}"
                  f"{(c['max_abs_total_diff'] or 0):>5.0f}")
        bv = r["between_variant_disagreement"]
        print(f"{'':<24}between-variant disagreement: rep1 {f(bv['batch1_rep1'])}  rep2 {f(bv['batch1_rep2'])}  "
              f"batched {f(bv['greedy_batched'])}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
