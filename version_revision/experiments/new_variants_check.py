"""Aggregation over new perturbations.

The 40 variants of experiment `new_variants` were never used in the main run: 10 new symptom
orders (seeds 101-110) x 2 names not used as a name level (Gabriel, James) x 2 descriptor
orders, same 20 personas, same decoding (T = 0.7, three completions, per-item median).

For each model it reports
  - the agreement measured on the new variants only: the same averaging simulation as Table 9
    (compute_metrics.averaging_sim, mean aggregator) run on the 40 new variants, so the two
    disjoint sets of n variants are both new (n = 5 and n = 10 need 10 and 20 valid new
    variants per persona);
  - the agreement across pools: the category of the mean of n new variants against the category
    of the mean of n variants of the main run, both drawn at random;
  - the share of personas whose mean over the 40 new variants falls in the same category as
    their mean over the 200 main variants;
  - DCHR, ADODL and ASHR of the mean of n new variants, and the bias of the new pool,
next to the values of the main run (results/summary_metrics.json, averaging_all).

Usage:
  python experiments/new_variants_check.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_metrics as cm  # noqa: E402

NS = (1, 2, 3, 5, 10, 20)
CROSS_NS = (5, 10)


def cross_pool_agreement(new, old, n, n_draws, rng):
    """Mean over personas of P(category of mean of n new == category of mean of n old)."""
    vals = []
    for p, a in new.items():
        b = old[p]
        A = a[rng.permuted(np.tile(np.arange(len(a)), (n_draws, 1)), axis=1)[:, :n]]
        B = b[rng.permuted(np.tile(np.arange(len(b)), (n_draws, 1)), axis=1)[:, :n]]
        vals.append((cm._aggregate(A, "mean")[0] == cm._aggregate(B, "mean")[0]).mean())
    return float(np.mean(vals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new_dir", default="results_revision/new_variants")
    p.add_argument("--main_dir", default="results")
    p.add_argument("--main", default="results/summary_metrics.json")
    p.add_argument("--gold_path", default="data/ground_truth/patients_data.jsonl")
    p.add_argument("--symptom_mappings", default="data/ground_truth/symptom_mappings.json")
    p.add_argument("--out", default="results_revision/summaries/new_variants.json")
    p.add_argument("--n_draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    gold = cm.load_gold_data(Path(args.gold_path))
    sym_map = cm.load_sym_map(Path(args.symptom_mappings))
    summary = json.loads(Path(args.main).read_text(encoding="utf-8"))
    df_new, stats_new, _, _ = cm.load_all_results(Path(args.new_dir))
    df_old, _, _, _ = cm.load_all_results(Path(args.main_dir))
    rng = np.random.default_rng(args.seed)
    res = {}
    for m, dn in sorted(df_new.groupby("model")):
        do = df_old[df_old["model"] == m]
        new = {q: g["predicted_bdi_total"].to_numpy() for q, g in dn.groupby("persona_id")}
        old = {q: g["predicted_bdi_total"].to_numpy() for q, g in do.groupby("persona_id")}
        sim = cm.averaging_sim(dn, gold, "all", ns=NS, n_draws=args.n_draws, seed=args.seed, sym_map=sym_map)
        cross = {str(n): cross_pool_agreement(new, old, n, args.n_draws, rng)
                 for n in CROSS_NS if min(len(v) for v in new.values()) >= n}
        same = [int(cm.cat_idx(cm.round_half_up(new[q].mean()))) == int(cm.cat_idx(cm.round_half_up(old[q].mean())))
                for q in new if q in old]
        res[m] = {"n_files": stats_new[m]["files"], "n_invalid": stats_new[m]["invalid"],
                  "n_valid_by_persona_min": int(min(len(v) for v in new.values())),
                  "averaging_new": sim, "cross_pool_agreement": cross,
                  "new_mean_same_category_as_main_mean": float(np.mean(same))}
    Path(args.out).write_text(json.dumps(res, indent=2, default=cm._json_default), encoding="utf-8")

    f = lambda v: "  -- " if v is None else f"{v:5.3f}"  # noqa: E731
    order = ["gemma-3-1b-it", "gemma-3-12b-it", "gemma-3-27b-it", "Llama-3.2-1B-Instruct",
             "Llama-3.1-8B-Instruct", "Qwen3.5-2B", "Qwen3.5-9B", "Qwen3.5-27B"]
    for m in order:
        r, a = res[m], summary[m]["averaging_all"]
        print(f"\n{m}  invalid {r['n_invalid']}/{r['n_files']}  min valid/persona {r['n_valid_by_persona_min']}  "
              f"same cat 40 new vs 200 main {r['new_mean_same_category_as_main_mean']:.2f}  "
              f"bias new {r['averaging_new']['bias']:+.2f} main {a['bias']:+.2f}")
        print(f"   {'n':>3} | {'agr main':>8} {'agr new':>8} {'cross':>6} | {'dchr M':>6} {'dchr N':>6} | "
              f"{'adodl M':>7} {'adodl N':>7} | {'ashr M':>6} {'ashr N':>6}")
        for n in NS:
            M = a["ns"].get(str(n), {}).get("mean", {})
            N = r["averaging_new"]["ns"].get(str(n), {}).get("mean", {})
            print(f"   {n:>3} | {f(M.get('agreement')):>8} {f(N.get('agreement')):>8} "
                  f"{f(r['cross_pool_agreement'].get(str(n))):>6} | {f(M.get('dchr')):>6} {f(N.get('dchr')):>6} | "
                  f"{f(M.get('adodl')):>7} {f(N.get('adodl')):>7} | {f(M.get('ashr')):>6} {f(N.get('ashr')):>6}")
        print(f"   n_0.9 main={a['n_for_agreement']['mean']['0.9']} new={r['averaging_new']['n_for_agreement']['mean']['0.9']}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
