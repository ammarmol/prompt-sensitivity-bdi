"""Persona-bootstrap intervals for quantities reported without one.

Reuses the estimators of compute_metrics.py and serving_stack.py on the stored results
(no new model runs). Personas are resampled with replacement (1000 draws, seed 0), with the
same draw applied to every quantity that enters a difference or a ratio (paired bootstrap).

  1. Difference between two models in ICC(A,1) and in mean flip rate (all model pairs).
  2. Within/between ratio of Table 3 after subtracting the serving-stack disagreement
     (a heuristic point estimate, not a bound), with its interval.
  3. Ratio of the symptom-order variance in Run 2 to that in Run 1 (same 20 personas).
  4. Nested-model comparison for transcript length: flip ~ distance + SD + model fixed
     effects, with and without log(words) (Delta R^2, Delta AIC, F-test).

Usage:
  python experiments/interval_checks.py --out results/summaries/interval_checks.json
"""
import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_metrics as cm  # noqa: E402
import serving_stack as ss  # noqa: E402

N_BOOT, SEED = 1000, 0
ci = lambda a: [float(v) for v in np.nanpercentile(np.asarray(a, float), [2.5, 97.5])]  # noqa: E731


def persona_index(df):
    return sorted(df["persona_id"].unique(), key=int)


def icc_flip_inputs(d, pids, n_personas):
    """Per-persona flip rate and the complete-variant score matrix, as in stability_ci."""
    flips = d.groupby("persona_id")["predicted_category"].apply(
        lambda c: float((c != cm.modal_category(c)).mean())).reindex(pids).to_numpy()
    key = ["name_id", "descriptor_order", "sympt_perm_id"]
    complete = d.groupby(key)["persona_id"].transform("nunique") == n_personas
    Y = d[complete].pivot_table(index="persona_id", columns=key, values="predicted_bdi_total").reindex(pids)
    return flips, Y.to_numpy()


def model_differences(df, boot_idx):
    pids = persona_index(df)
    P = len(pids)
    inp = {m: icc_flip_inputs(df[df["model"] == m], pids, P) for m in sorted(df["model"].unique())}
    est, draws = {}, {}
    for m, (f, Y) in inp.items():
        est[m] = {"flip": float(f.mean()), "icc": float(cm.icc_two_way(Y)[1])}
        draws[m] = {"flip": np.array([f[i].mean() for i in boot_idx]),
                    "icc": np.array([cm.icc_two_way(Y[i])[1] for i in boot_idx])}
    out = {}
    for a, b in combinations(sorted(inp), 2):
        out[f"{a} - {b}"] = {k: {"est": est[a][k] - est[b][k], "ci": ci(draws[a][k] - draws[b][k])}
                             for k in ("flip", "icc")}
    return {"estimates": est, "differences": out}


def noise_per_persona(d, seed=SEED, n_resamples=20):
    """Per-persona sums for the within/between disagreement of sampling_noise (same RNG use)."""
    rng = np.random.default_rng(seed)
    prompts = [(r.persona_id, np.asarray(r.sample_totals, float)) for r in d.itertuples(index=False)
               if len(r.sample_totals) >= 2]
    w_sum, w_n = defaultdict(float), defaultdict(int)
    for pid, y in prompts:
        w_sum[pid] += cm.pair_disagreement(cm.cat_idx(y))
        w_n[pid] += 1
    by_persona = defaultdict(list)
    for pid, y in prompts:
        by_persona[pid].append(y)
    b = defaultdict(list)
    for _ in range(n_resamples):
        for pid, ys in by_persona.items():
            tot = np.array([y[rng.integers(len(y))] for y in ys])
            b[pid].append(cm.pair_disagreement(cm.cat_idx(tot)))
    return w_sum, w_n, {p: float(np.mean(v)) for p, v in b.items()}


def serving_per_persona(runs, model):
    """Per-persona counts of prompts whose category differs between two serving-stack runs."""
    r1, r2, g = (runs[r].get(model, {}) for r in ("batch1_rep1", "batch1_rep2", "greedy"))
    out = {}
    for name, other in (("rep1_vs_rep2", r2), ("batch1_vs_batched", g)):
        diff, n = defaultdict(int), defaultdict(int)
        for k, (v1, _, t1) in r1.items():
            if k in other and v1 and other[k][0]:
                pid = k[1]
                n[pid] += 1
                diff[pid] += ss.category(t1) != ss.category(other[k][2])
        out[name] = (diff, n)
    return out


def adjusted_ratio(df, runs, boot_idx):
    res = {}
    for m in sorted(df["model"].unique()):
        d = df[df["model"] == m]
        w_sum, w_n, b = noise_per_persona(d)
        pids = sorted(b, key=int)
        sv = serving_per_persona(runs, m)
        if not any(sv[k][1] for k in sv):
            continue

        def stat(sel):
            within = sum(w_sum[pids[i]] for i in sel) / sum(w_n[pids[i]] for i in sel)
            between = float(np.mean([b[pids[i]] for i in sel]))
            serv = max(sum(sv[k][0][str(pids[i])] for i in sel) / max(1, sum(sv[k][1][str(pids[i])] for i in sel))
                       for k in sv)
            return within / between, max(0.0, within - serv) / between, serv

        point = stat(range(len(pids)))
        draws = np.array([stat(i) for i in boot_idx])
        res[m] = {"ratio": {"est": point[0], "ci": ci(draws[:, 0])},
                  "adjusted_ratio": {"est": point[1], "ci": ci(draws[:, 1])},
                  "serving_disagreement": {"est": point[2], "ci": ci(draws[:, 2])}}
    return res


def symptom_variance_ratio(df1, df2, boot_idx):
    res = {}
    for m in sorted(set(df1["model"]) & set(df2["model"])):
        Z, miss = [], []
        for df in (df1, df2):
            d = df[df["model"] == m]
            assert persona_index(d) == persona_index(df1[df1["model"] == m])
            z, n = cm._impute_additive(cm._build_array(d))
            Z.append(z)
            miss.append(n)
        a, b = cm.FACTOR_TERMS["symptom_order"]
        # as in variance_components: point estimate with the imputed cells removed from the
        # residual df, bootstrap draws without that correction
        sv = lambda z, n=0: (lambda v: v[a] + v[b])(cm._components(z, n)["var"])  # noqa: E731
        v1, v2 = sv(Z[0], miss[0]), sv(Z[1], miss[1])
        draws = [(sv(Z[1][i]), sv(Z[0][i])) for i in boot_idx]
        res[m] = {"run1": v1, "run2": v2, "ratio": {"est": v2 / v1, "ci": ci([x / y for x, y in draws])}}
    return res


def length_nested(pairs):
    d = pd.DataFrame(pairs).dropna(subset=["flip", "dist_to_cut", "sd", "words"])
    d["log_words"] = np.log(d["words"].astype(float))
    base = smf.ols("flip ~ dist_to_cut + sd + C(model)", d).fit()
    full = smf.ols("flip ~ dist_to_cut + sd + log_words + C(model)", d).fit()
    f = anova_lm(base, full)
    return {"n": int(len(d)), "r2_base": float(base.rsquared), "r2_full": float(full.rsquared),
            "delta_r2": float(full.rsquared - base.rsquared),
            "aic_base": float(base.aic), "aic_full": float(full.aic), "delta_aic": float(full.aic - base.aic),
            "bic_base": float(base.bic), "bic_full": float(full.bic), "delta_bic": float(full.bic - base.bic),
            "F": float(f["F"].iloc[1]), "F_p": float(f["Pr(>F)"].iloc[1])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    p.add_argument("--summary", default="results/summary_metrics.json")
    p.add_argument("--out", default="results/summaries/interval_checks.json")
    args = p.parse_args()
    root = Path(args.root)
    df1 = cm.load_all_results(root / "main")[0]
    df2 = cm.load_all_results(root / "external_run2")[0]
    P = df1["persona_id"].nunique()
    rng = np.random.default_rng(SEED)
    boot_idx = [rng.integers(0, P, P) for _ in range(N_BOOT)]
    runs = {r: ss.load_run(root / r) for r in ("batch1_rep1", "batch1_rep2", "greedy")}
    pairs = json.loads(Path(args.summary).read_text())["_cross_model"]["flip_distance"]["pairs"]
    out = {"n_boot": N_BOOT, "seed": SEED,
           "model_differences": model_differences(df1, boot_idx),
           "adjusted_ratio": adjusted_ratio(df1, runs, boot_idx),
           "symptom_variance_run2_over_run1": symptom_variance_ratio(df1, df2, boot_idx),
           "length_nested": length_nested(pairs)}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
