"""Fixed-prompt control at equal budget.

The baseline prompt (V1 descriptors, canonical symptom order, anonymous name) was sampled 120
times per persona and model at T = 0.7 (experiment `fixed_prompt`). The 120 completions are
split, in generation order, into 40 sets of three, and each set is scored exactly like a
variant of the main run (per-symptom median of its valid completions, rounded half up; sets
without a valid completion are dropped). These 40 "fixed-prompt sets" are passed to the same
averaging simulation as the 200 variants (compute_metrics.averaging_sim, mean aggregator), so
that n sets (3n completions) of one prompt are compared with n randomized variants (3n
completions) under the same aggregation rule.

It also reports the repeatability of the median scores of one prompt: the probability
that two medians of the same prompt fall in different categories, to compare with the
between-variant disagreement of the medians in Table 3; and the category of the 40-set mean of
the fixed prompt against that of the mean over the 200 variants.

Usage:
  python experiments/fixed_prompt_control.py
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_metrics as cm  # noqa: E402

SET_SIZE = 3
NS = (1, 2, 3, 5, 10, 20)


def median_half_up(score_dicts):
    return {s: math.floor(statistics.median([d[s] for d in score_dicts]) + 0.5) for s in cm.SYMPTOMS}


def load_sets(root: Path):
    """{model: DataFrame of fixed-prompt sets}, plus single-completion totals per model and persona."""
    rows, singles = defaultdict(list), defaultdict(dict)
    for path in root.rglob("persona_*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        samples = (d.get("history") or [{}])[-1].get("samples", [])
        ok = lambda s: s.get("valid") and s.get("predicted_scores") and set(cm.SYMPTOMS) <= set(s["predicted_scores"])  # noqa: E731
        singles[d["model"]][str(d["persona_id"])] = [s["predicted_bdi_total"] for s in samples if ok(s)]
        for k in range(0, len(samples), SET_SIZE):
            valid = [s["predicted_scores"] for s in samples[k:k + SET_SIZE] if ok(s)]
            if not valid:
                continue
            sc = median_half_up(valid)
            rows[d["model"]].append({"persona_id": str(d["persona_id"]), "set": k // SET_SIZE,
                                     "predicted_scores": sc, "predicted_bdi_total": float(sum(sc.values())),
                                     "descriptor_order": "v1", "name_id": 0, "n_valid": len(valid)})
    return {m: pd.DataFrame(r) for m, r in rows.items()}, singles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results_revision/fixed_prompt")
    p.add_argument("--main", default="results/summary_metrics.json")
    p.add_argument("--gold_path", default="data/ground_truth/patients_data.jsonl")
    p.add_argument("--symptom_mappings", default="data/ground_truth/symptom_mappings.json")
    p.add_argument("--out", default="results_revision/summaries/fixed_prompt.json")
    p.add_argument("--n_draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    gold = cm.load_gold_data(Path(args.gold_path))
    sym_map = cm.load_sym_map(Path(args.symptom_mappings))
    main_summary = json.loads(Path(args.main).read_text(encoding="utf-8"))
    sets, singles = load_sets(Path(args.root))
    res = {}
    for m, df in sorted(sets.items()):
        sim = cm.averaging_sim(df, gold, "all", ns=NS, n_draws=args.n_draws, seed=args.seed, sym_map=sym_map)
        cats = {pid: cm.cat_idx(g["predicted_bdi_total"].to_numpy()) for pid, g in df.groupby("persona_id")}
        within_median = float(np.mean([cm.pair_disagreement(c) for c in cats.values()]))
        within_single = float(np.mean([cm.pair_disagreement(cm.cat_idx(np.asarray(v, float)))
                                       for v in singles[m].values() if len(v) > 1]))
        # category of the fixed-prompt mean (40 sets) vs category of the mean over the 200 variants
        pv = main_summary[m]["per_persona_metrics"]
        fixed_mean = df.groupby("persona_id")["predicted_bdi_total"].mean()
        same_cat = [int(cm.cat_idx(fixed_mean[pid])) == int(cm.cat_idx(pv[pid]["mean"]))
                    for pid in fixed_mean.index if pid in pv]
        res[m] = {"n_sets": int(len(df)), "n_sets_by_persona_min": int(df.groupby("persona_id").size().min()),
                  "averaging_fixed": sim,
                  "within_prompt_disagreement_median": within_median,
                  "within_prompt_disagreement_single": within_single,
                  "fixed_mean_same_category_as_variant_mean": float(np.mean(same_cat)),
                  # pooled over all sets and personas, as the bias of Tables 6 and 9
                  "fixed_bias": float(np.mean(df["predicted_bdi_total"] - df["persona_id"].map(lambda q: gold[q]["bdi_score"])))}
    Path(args.out).write_text(json.dumps(res, indent=2, default=cm._json_default), encoding="utf-8")

    order = ["gemma-3-1b-it", "gemma-3-12b-it", "gemma-3-27b-it", "Llama-3.2-1B-Instruct",
             "Llama-3.1-8B-Instruct", "Qwen3.5-2B", "Qwen3.5-9B", "Qwen3.5-27B"]
    f = lambda v: "  -- " if v is None else f"{v:5.3f}"  # noqa: E731
    for m in order:
        r, a = res[m], main_summary[m]["averaging_all"]
        print(f"\n{m}  sets={r['n_sets']} (min/persona {r['n_sets_by_persona_min']})  "
              f"within-prompt disagreement median={r['within_prompt_disagreement_median']:.3f} "
              f"single={r['within_prompt_disagreement_single']:.3f}  between-variant median (Table 3)="
              f"{main_summary[m]['sampling_noise']['between_pair_disagreement_median']:.3f}  "
              f"same cat as 200-variant mean={r['fixed_mean_same_category_as_variant_mean']:.2f}  "
              f"bias fixed={r['fixed_bias']:+.2f} variants={main_summary[m]['erisk_metrics']['all_conditions']['bias']:+.2f}")
        print(f"   {'n':>3} | {'agree P':>7} {'agree F':>7} | {'dchr P':>6} {'dchr F':>6} | {'adodl P':>7} {'adodl F':>7} | {'ashr P':>6} {'ashr F':>6}")
        for n in NS:
            P, F = a["ns"].get(str(n), {}).get("mean", {}), r["averaging_fixed"]["ns"].get(str(n), {}).get("mean", {})
            print(f"   {n:>3} | {f(P.get('agreement')):>7} {f(F.get('agreement')):>7} | {f(P.get('dchr')):>6} {f(F.get('dchr')):>6} | "
                  f"{f(P.get('adodl')):>7} {f(F.get('adodl')):>7} | {f(P.get('ashr')):>6} {f(F.get('ashr')):>6}")
        print(f"   n_0.9 prompts={a['n_for_agreement']['mean']['0.9']} fixed={r['averaging_fixed']['n_for_agreement']['mean']['0.9']}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
