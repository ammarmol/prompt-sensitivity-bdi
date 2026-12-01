"""Consistency, accuracy and aggregation metrics of the BDI-II scoring experiment.

Reads the per-variant results and writes results/summary_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.formula.api as smf
from matplotlib.cbook import boxplot_stats
from scipy import stats
from scipy.stats import f as f_dist
from scipy.stats import norm
from statsmodels.stats.inter_rater import fleiss_kappa
from statsmodels.stats.multitest import multipletests

# Constants

SEVERITY_ORDER = ["minimal", "mild", "moderate", "severe"]
CUTS = (9, 18, 29)  # upper bound of minimal / mild / moderate (official eRisk cut-offs)
CUTS_ARR = np.array(CUTS)
CUT_EDGES = CUTS_ARR + 0.5  # 9.5 / 18.5 / 29.5: boundaries on the continuous score axis
MAX_BDI = 63
N_CONDITIONS = 2 * 10 * 10

SYMPTOMS = [
    "Sadness", "Pessimism", "Past failure", "Loss of pleasure", "Guilty feelings",
    "Punishment feelings", "Self-dislike", "Self-criticalness", "Suicidal thoughts or wishes",
    "Crying", "Agitation", "Loss of interest", "Indecisiveness", "Worthlessness",
    "Loss of energy", "Changes in sleeping pattern", "Irritability", "Changes in appetite",
    "Concentration difficulty", "Tiredness or fatigue", "Loss of interest in sex",
]

# Perturbation factors: column that varies, and the columns held fixed (besides persona)
DIMENSIONS = {
    "patient_name": {"vary": "name_id", "others": ["sympt_perm_id", "descriptor_order"]},
    "symptom_order": {"vary": "sympt_perm_id", "others": ["name_id", "descriptor_order"]},
    "descriptor_order": {"vary": "descriptor_order", "others": ["name_id", "sympt_perm_id"]},
}
SD_DIM_KEYS = {"name": "patient_name", "descriptor_order": "descriptor_order",
               "symptom_order": "symptom_order"}

PERSONA_NAMES = {
    "0": "Aisha", "1": "Alex", "2": "Amara", "3": "Amir", "4": "Carlos",
    "5": "Daniel", "6": "Elena", "7": "Emma", "8": "Ethan", "9": "Gabriel",
    "10": "James", "11": "Javier", "12": "Laura", "13": "Linda", "14": "Marco",
    "15": "Maria", "16": "Maya", "17": "Noah", "18": "Priya", "19": "Sofia",
}


RQ3_PAIRS = {
    "flip_rate_vs_dchr": ("flip_rate", "dchr"),
    "flip_rate_vs_adodl": ("flip_rate", "adodl"),
    "kappa_vs_dchr": ("kappa", "dchr"),
    "kappa_vs_adodl": ("kappa", "adodl"),
}
RQ3_EXPLORATORY_PAIRS = {
    "mean_sd_vs_dchr": ("mean_sd", "dchr"),
    "mean_sd_vs_adodl": ("mean_sd", "adodl"),
    "mean_icc_a1_vs_dchr": ("mean_icc_a1", "dchr"),
    "mean_icc_a1_vs_adodl": ("mean_icc_a1", "adodl"),
    "mean_icc_c1_vs_dchr": ("mean_icc_c1", "dchr"),
    "mean_icc_c1_vs_adodl": ("mean_icc_c1", "adodl"),
}

TERM_NAMES = {"p": "persona", "d": "descriptor_order", "s": "symptom_order", "n": "patient_name",
              "pd": "persona_x_descriptor_order", "ps": "persona_x_symptom_order",
              "pn": "persona_x_patient_name", "res": "residual"}
FACTOR_TERMS = {"descriptor_order": ("d", "pd"), "symptom_order": ("s", "ps"),
                "patient_name": ("n", "pn")}

AGGREGATORS = ("mean", "median", "vote")
AVG_NS = (1, 2, 3, 5, 10, 20, 40)
AGREEMENT_TARGETS = (0.8, 0.9)

TIER_ORDER = ("Small", "Medium", "Large")
_PARAMS_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])")


# Basic helpers

def round_half_up(x):
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def cat_idx(x):
    """Category index 0..3 (vectorised) of integer-rounded BDI-II totals."""
    return np.searchsorted(CUTS_ARR, round_half_up(x), side="left")


def get_depression_category(total) -> str:
    if total is None or pd.isna(total):
        return "unknown"
    return SEVERITY_ORDER[int(cat_idx(total))]


def modal_category(cats: pd.Series) -> str:
    """Most frequent category; ties are broken toward the less severe one."""
    counts = cats.value_counts()
    tied = counts[counts == counts.max()].index
    return min(tied, key=SEVERITY_ORDER.index)


def flip_vs_mode(c) -> float:
    """Share of integer category codes that differ from the modal one."""
    return 1.0 - np.bincount(c, minlength=4).max() / len(c)


def pair_disagreement(c) -> float:
    """Probability that two different draws fall in different categories (unbiased)."""
    n, cnt = len(c), np.bincount(c, minlength=4)
    return float(1.0 - (cnt * (cnt - 1)).sum() / (n * (n - 1)))


def normalize_symptom(name: str, sym_map: dict) -> str:
    if name is None:
        return name
    key = name.strip().lower()
    if key in sym_map:
        return sym_map[key]
    for canonical in SYMPTOMS:
        if canonical.lower() == key:
            return canonical
    return name.strip()


def get_top4(symptom_scores: dict) -> list:
    """Four highest-scored symptoms; ties are broken by canonical BDI-II item order."""
    order_index = {s: i for i, s in enumerate(SYMPTOMS)}
    ranked = sorted(symptom_scores.items(),
                    key=lambda kv: (-kv[1], order_index.get(kv[0], len(SYMPTOMS))))
    return [k for k, _ in ranked[:4]]


def expected_flip_gaussian(mu, sd) -> float:
    """Expected flip rate if the totals were N(mu, sd): 1 - P(modal category)."""
    if not sd or sd <= 0:
        return 0.0
    cdf = norm.cdf((CUT_EDGES - mu) / sd)
    return float(1.0 - np.diff(np.concatenate([[0.0], cdf, [1.0]])).max())


def model_params_b(name: str):
    """Parameter count in billions parsed from the model name (None if absent)."""
    found = _PARAMS_RE.findall(name.split("/")[-1])
    return float(found[-1]) if found else None


def model_family(name: str) -> str:
    n = name.lower()
    for fam in ("gemma", "llama", "qwen"):
        if fam in n:
            return fam
    return "other"


def size_tier(params_b):
    if params_b is None:
        return None
    return "Small" if params_b <= 3 else "Medium" if params_b <= 13 else "Large"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


# Data loading

def load_gold_data(gold_path: Path) -> dict:
    gold = {}
    with open(gold_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{gold_path}:{lineno}: invalid JSON ({e})") from e
            if item.get("patient_id") is None:
                continue
            persona_id = str(int(item["patient_id"]) - 1)
            gold[persona_id] = {
                "bdi_score": item.get("bdi_score"),
                "gold_category": get_depression_category(item.get("bdi_score")),
                "patient_key_symptoms": item.get("patient_key_symptoms", []),
            }
    return gold


def load_sym_map(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {v.lower(): c for c, vs in data["symptom_mappings"].items() for v in vs}


def load_symptom_orders(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        orders = json.load(f)
    for k, order in orders.items():
        if sorted(order) != sorted(SYMPTOMS):
            raise ValueError(f"{path}: order {k!r} is not a permutation of the 21 BDI-II symptoms")
    return {str(k): v for k, v in orders.items()}


def _read_factor(d: dict, keys: list, tag: str, tag_regex: str, cast):
    for k in keys:
        if d.get(k) is not None:
            return cast(d[k]), False
    m = re.search(tag_regex, tag)
    if m:
        return cast(m.group(1)), True
    raise KeyError(f"factor {keys[0]!r} missing and not recoverable from tag {tag!r}")


def load_all_results(results_dir: Path, symptom_orders: dict | None = None):
    """Returns (DataFrame of valid variants, per-model file stats, invalid counts per
    model and persona, load info)."""
    records = []
    file_stats = defaultdict(lambda: {"files": 0, "invalid": 0})
    invalid_by_persona = defaultdict(lambda: defaultdict(int))
    n_errors = n_fallback = 0

    for path in sorted(results_dir.rglob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict) or "persona_id" not in d:
                continue
            model_name = d.get("model") or path.parent.parent.name
            file_stats[model_name]["files"] += 1
            if not d.get("final_valid") or d.get("predicted_bdi_total") is None:
                file_stats[model_name]["invalid"] += 1
                invalid_by_persona[model_name][str(d["persona_id"])] += 1
                continue

            tag = str(d.get("prompt_version", ""))
            name_id, f1 = _read_factor(d, ["name_id"], tag, r"exp[-_]?(\d+)", int)
            desc, f2 = _read_factor(d, ["descriptor_order"], tag, r"prompt[-_]?(v\d+)",
                                    lambda x: str(x).lower())
            perm, f3 = _read_factor(d, ["symptom_order_id", "sympt_perm_id"], tag,
                                    r"(?:sympt[-_]?perm|perm)[-_]?(\d+)", int)
            n_fallback += int(f1 or f2 or f3)

            predicted_bdi = float(d["predicted_bdi_total"])
            hist = d.get("history") or []
            final = hist[-1] if hist else {}
            sample_totals = [s["predicted_bdi_total"] for s in final.get("samples", [])
                             if s.get("valid") and s.get("predicted_bdi_total") is not None]
            order = d.get("symptom_list") or d.get("symptom_order_list")

            records.append({
                "model": model_name, "persona_id": str(d["persona_id"]),
                "name_id": name_id, "descriptor_order": desc, "sympt_perm_id": perm,
                "predicted_bdi_total": predicted_bdi,
                "predicted_category": get_depression_category(predicted_bdi),
                "predicted_scores": d.get("predicted_scores") or {},
                "sample_totals": sample_totals,
                "order_list": order if isinstance(order, list) else None,
            })
        except Exception as e:  # noqa: BLE001
            n_errors += 1
            if n_errors <= 5:
                print(f"[load error] {path}: {e!r}")

    if n_errors:
        print(f"[load] {n_errors} files could not be read (first 5 shown above)")
    if n_fallback:
        print(f"[load] {n_fallback} files had factors recovered from the legacy prompt tag")
    if not records:
        raise FileNotFoundError(f"No valid result JSONs found in {results_dir}")

    df = pd.DataFrame(records)
    if symptom_orders:
        mapped = df["sympt_perm_id"].map(lambda i: symptom_orders.get(str(i)))
        df["order_list"] = [o if o is not None else m for o, m in zip(df["order_list"], mapped)]
    return (df, dict(file_stats), {m: dict(v) for m, v in invalid_by_persona.items()},
            {"n_errors": n_errors, "n_tag_fallbacks": n_fallback})


# Raw dispersion and category flips (Table 1)

def descriptive_dispersion(df_model: pd.DataFrame, supplementary: bool = False) -> dict:
    per_persona = df_model.groupby("persona_id")["predicted_bdi_total"]
    sd = per_persona.std()
    mean_score = df_model["predicted_bdi_total"].mean()
    out = {"mean_bdi": float(mean_score), "mean_sd": float(sd.mean())}
    if supplementary:  # Range and CV are no longer reported in the paper
        out["mean_range"] = float(per_persona.apply(lambda x: x.max() - x.min()).mean())
        out["cv"] = float(sd.mean() / mean_score) if mean_score != 0 else None
    return out


def per_persona_dispersion(df_model: pd.DataFrame, gold: dict) -> dict:
    per_persona = df_model.groupby("persona_id")["predicted_bdi_total"]
    sd = per_persona.std()
    rng = per_persona.apply(lambda x: x.max() - x.min())
    out = {}
    for pid in sd.index:
        g = gold.get(pid, {})
        out[pid] = {"sd": float(sd[pid]) if pd.notna(sd[pid]) else None,
                    "range": float(rng[pid]) if pd.notna(rng[pid]) else None,
                    "gold_bdi": g.get("bdi_score"), "gold_category": g.get("gold_category")}
    return out


def flip_rate_by_persona(df_model: pd.DataFrame) -> dict:
    s = df_model.groupby("persona_id")["predicted_category"].apply(
        lambda cats: float((cats != modal_category(cats)).mean()))
    return {str(pid): v for pid, v in s.items()}


def flip_rate_invalid_as_flip(df_model: pd.DataFrame, invalid_counts: dict) -> float:
    """Mean per-persona flip rate when invalid variants are counted as flips. Excluding invalid
    variants favours models that fail more often (Gemma-3-1B); this is the pessimistic bound."""
    rates = []
    for pid, cats in df_model.groupby("persona_id")["predicted_category"]:
        n_inv = invalid_counts.get(str(pid), 0)
        n_flip = int((cats != modal_category(cats)).sum())
        rates.append((n_flip + n_inv) / (len(cats) + n_inv))
    return float(np.mean(rates))


def flip_rate_summary(flip_by_persona: dict, threshold: float = 0.5, low_threshold: float = 0.2) -> dict:
    """Mean/median of the per-persona flip rates, number of personas above `threshold` (50%) and
    above `low_threshold` (20%), and the highest per-persona flip rate."""
    if not flip_by_persona:
        return {"mean_phi": None, "median_phi": None, "pct_personas_over_threshold": None,
                "n_personas_over_threshold": 0, "n_personas_over_20pct": 0, "n_personas": 0,
                "max_phi": None, "max_phi_persona_id": None, "max_phi_persona_name": None}
    values = pd.Series(flip_by_persona, dtype=float)
    n_over = int((values > threshold).sum())
    pid = values.idxmax()
    return {"mean_phi": float(values.mean()), "median_phi": float(values.median()),
            "pct_personas_over_threshold": float(n_over / len(values)),
            "n_personas_over_threshold": n_over,
            "n_personas_over_20pct": int((values > low_threshold).sum()),
            "n_personas": len(values),
            "max_phi": float(values.max()), "max_phi_persona_id": str(pid),
            "max_phi_persona_name": PERSONA_NAMES.get(str(pid), str(pid))}


def compute_fleiss_kappa(df_model: pd.DataFrame, n_personas: int) -> dict:
    """Fleiss' kappa, variants as raters. Only variants valid for ALL personas are used."""
    key = ["name_id", "descriptor_order", "sympt_perm_id"]
    complete = df_model.groupby(key)["persona_id"].transform("nunique") == n_personas
    d = df_model[complete]
    if d.empty:
        return {"kappa": None, "n_variants": 0}
    counts = (d.groupby(["persona_id", "predicted_category"]).size()
                .unstack(fill_value=0).reindex(columns=SEVERITY_ORDER, fill_value=0))
    return {"kappa": float(fleiss_kappa(counts.values, method="fleiss")),
            "n_variants": int(d[key].drop_duplicates().shape[0])}


def score_reliability(df_model: pd.DataFrame, n_personas: int) -> dict:
    """Score-level reliability across prompt variants, independent of the severity cut-offs.

    ICC(A,1) and ICC(C,1) with personas as targets and variants as raters, on the variants
    valid for all personas (same listwise deletion as Fleiss' kappa). ICC(A,1) is the expected
    agreement of the total score between two single prompts. MAD is the median absolute
    deviation of the total from the persona's median, averaged over personas (BDI-II points).
    """
    key = ["name_id", "descriptor_order", "sympt_perm_id"]
    complete = df_model.groupby(key)["persona_id"].transform("nunique") == n_personas
    d = df_model[complete]
    g = df_model.groupby("persona_id")["predicted_bdi_total"]
    mad = g.apply(lambda x: float((x - x.median()).abs().median()))
    out = {"mean_mad": float(mad.mean()), "icc_a1": None, "icc_c1": None, "n_variants": 0}
    if d.empty:
        return out
    Y = d.pivot_table(index="persona_id", columns=key, values="predicted_bdi_total")
    icc_c, icc_a = icc_two_way(Y.to_numpy())
    out.update({"icc_a1": icc_a, "icc_c1": icc_c, "n_variants": int(Y.shape[1])})
    return out


def stability_ci(df_model: pd.DataFrame, n_personas: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% persona-bootstrap percentile intervals (personas resampled with replacement) for the
    model-level stability metrics of Table 1: mean flip rate, Fleiss' kappa and ICC(A,1).
    Kappa and ICC use the variants valid for all personas, as their point estimates."""
    flips = df_model.groupby("persona_id")["predicted_category"].apply(
        lambda c: float((c != modal_category(c)).mean()))
    pids = list(flips.index)
    key = ["name_id", "descriptor_order", "sympt_perm_id"]
    complete = df_model.groupby(key)["persona_id"].transform("nunique") == n_personas
    d = df_model[complete]
    counts = (d.groupby(["persona_id", "predicted_category"]).size()
                .unstack(fill_value=0).reindex(index=pids, columns=SEVERITY_ORDER, fill_value=0))
    Y = d.pivot_table(index="persona_id", columns=key, values="predicted_bdi_total").reindex(pids)
    rng = np.random.default_rng(seed)
    f_b, k_b, i_b = [], [], []
    P = len(pids)
    for _ in range(n_boot):
        idx = rng.integers(0, P, P)
        f_b.append(float(flips.to_numpy()[idx].mean()))
        if not d.empty:
            k_b.append(float(fleiss_kappa(counts.to_numpy()[idx], method="fleiss")))
            _, icc_a = icc_two_way(Y.to_numpy()[idx])
            i_b.append(icc_a)
    ci = lambda a: [float(v) for v in np.nanpercentile(np.asarray(a, float), [2.5, 97.5])] if a else None  # noqa: E731
    return {"mean_flip_ci": ci(f_b), "fleiss_kappa_ci": ci(k_b), "icc_a1_ci": ci(i_b), "n_boot": n_boot}


# Flip rate vs distance to the nearest cut-off

def persona_metrics(df_model: pd.DataFrame, gold: dict) -> dict:
    """Per persona: mean/SD of the totals, flip, distance of the mean to the nearest cut-off,
    flip expected from (mean, SD) alone under a Gaussian, and error against the gold score."""
    out = {}
    for pid, sub in df_model.groupby("persona_id"):
        x = sub["predicted_bdi_total"].to_numpy(float)
        mu, sd = float(x.mean()), float(x.std(ddof=1))
        modal = modal_category(sub["predicted_category"])
        g = (gold.get(pid) or {}).get("bdi_score")
        out[str(pid)] = {
            "mean": mu, "sd": sd,
            "flip": float((sub["predicted_category"] != modal).mean()),
            "dist_to_cut": float(np.abs(CUT_EDGES - mu).min()),
            "expected_flip": expected_flip_gaussian(mu, sd),
            "gold_bdi": g,
            "abs_bias": None if g is None else float(abs(mu - g)),
            "modal_wrong": None if g is None else bool(modal != get_depression_category(g)),
        }
    return out


def flip_threshold_summary(pm: dict) -> dict:
    d = pd.DataFrame(pm).T.astype({"flip": float, "dist_to_cut": float, "expected_flip": float})
    rho, p = stats.spearmanr(d["dist_to_cut"], d["flip"])
    rho_e, _ = stats.spearmanr(d["expected_flip"], d["flip"])
    return {"spearman_dist_flip": float(rho), "p_value": float(p),
            "mean_observed_flip": float(d["flip"].mean()),
            "mean_expected_flip_gaussian": float(d["expected_flip"].mean()),
            "spearman_expected_observed": float(rho_e), "n_personas": len(d)}


# Variance components (RQ1): crossed random effects, balanced design, points^2

def _build_array(df_model: pd.DataFrame):
    personas = sorted(df_model["persona_id"].unique(), key=int)
    descs = sorted(df_model["descriptor_order"].unique())
    perms = sorted(df_model["sympt_perm_id"].unique())
    names = sorted(df_model["name_id"].unique())
    ix = [{v: i for i, v in enumerate(vals)} for vals in (personas, descs, perms, names)]
    Y = np.full((len(personas), len(descs), len(perms), len(names)), np.nan)
    for r in df_model[["persona_id", "descriptor_order", "sympt_perm_id", "name_id",
                       "predicted_bdi_total"]].itertuples(index=False):
        Y[ix[0][r[0]], ix[1][r[1]], ix[2][r[2]], ix[3][r[3]]] = r[4]
    return Y


def _impute_additive(Y: np.ndarray, iters: int = 100):
    """Fill missing cells (invalid variants) iteratively with the fit of the model with all
    persona x factor terms (Yates' missing-cell method); returns (complete array, n filled)."""
    miss = np.isnan(Y)
    if not miss.any():
        return Y, 0
    Z = np.where(miss, np.nanmean(Y), Y)
    for _ in range(iters):
        m_p = Z.mean((1, 2, 3), keepdims=True)
        fit = (Z.mean((2, 3), keepdims=True) + Z.mean((1, 3), keepdims=True)
               + Z.mean((1, 2), keepdims=True) - 2 * m_p)
        new = np.where(miss, fit, Y)
        done = np.abs(new - Z).max() < 1e-7
        Z = new
        if done:
            break
    return Z, int(miss.sum())


def _components(Z: np.ndarray, n_missing: int = 0):
    P, D, S, N = Z.shape
    n_obs, mu = Z.size, Z.mean()
    m = {"p": Z.mean((1, 2, 3)), "d": Z.mean((0, 2, 3)), "s": Z.mean((0, 1, 3)),
         "n": Z.mean((0, 1, 2)), "pd": Z.mean((2, 3)), "ps": Z.mean((1, 3)), "pn": Z.mean((1, 2))}
    ss = {"p": D * S * N * ((m["p"] - mu) ** 2).sum(),
          "d": P * S * N * ((m["d"] - mu) ** 2).sum(),
          "s": P * D * N * ((m["s"] - mu) ** 2).sum(),
          "n": P * D * S * ((m["n"] - mu) ** 2).sum()}
    ss["pd"] = S * N * ((m["pd"] - m["p"][:, None] - m["d"][None, :] + mu) ** 2).sum()
    ss["ps"] = D * N * ((m["ps"] - m["p"][:, None] - m["s"][None, :] + mu) ** 2).sum()
    ss["pn"] = D * S * ((m["pn"] - m["p"][:, None] - m["n"][None, :] + mu) ** 2).sum()
    df = {"p": P - 1, "d": D - 1, "s": S - 1, "n": N - 1, "pd": (P - 1) * (D - 1),
          "ps": (P - 1) * (S - 1), "pn": (P - 1) * (N - 1)}
    ss_res = ((Z - mu) ** 2).sum() - sum(ss.values())
    df_res = n_obs - 1 - sum(df.values()) - n_missing
    MS = {k: ss[k] / df[k] for k in ss}
    ms_res = max(ss_res, 0.0) / df_res
    L = {"p": P, "d": D, "s": S, "n": N, "pd": P * D, "ps": P * S, "pn": P * N}
    c = {k: n_obs / v for k, v in L.items()}  # observations per cell of each term
    var = {"res": ms_res}
    for t in ("pd", "ps", "pn"):
        var[t] = max(0.0, (MS[t] - ms_res) / c[t])
    for t, inter in (("d", "pd"), ("s", "ps"), ("n", "pn")):
        var[t] = max(0.0, (MS[t] - ms_res - c[inter] * var[inter]) / c[t])
    var["p"] = max(0.0, (MS["p"] - ms_res - sum(c[t] * var[t] for t in ("pd", "ps", "pn"))) / c["p"])
    return {"var": var, "MS": MS, "df": df, "means": m}


def variance_components(df_model: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
                        with_tests: bool = False, n_perm: int = 20000):
    """Returns (variance-component summary, persona-level tests). The tests (F against the
    persona x factor interaction, Wilcoxon and permutation for the descriptor) are only
    computed with ``with_tests`` (--supplementary); the paper uses the bootstrap intervals."""
    Z, n_miss = _impute_additive(_build_array(df_model))
    P, D = Z.shape[0], Z.shape[1]
    fit = _components(Z, n_miss)
    var, MS, df, m = fit["var"], fit["MS"], fit["df"], fit["means"]
    factor_var = {f: var[a] + var[b] for f, (a, b) in FACTOR_TERMS.items()}
    # Descriptor effect: persona-level mean difference V2 - V1 (levels are sorted: v1, v2)
    delta = (m["pd"][:, 1] - m["pd"][:, 0]) if D == 2 else None

    rng = np.random.default_rng(seed)
    comp_b, fv_b, diff_b, delta_b = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, P, P)
        vb = _components(Z[idx])["var"]
        comp_b.append([vb[t] for t in TERM_NAMES])
        fv = {f: vb[a] + vb[b] for f, (a, b) in FACTOR_TERMS.items()}
        fv_b.append([fv[f] for f in FACTOR_TERMS])
        diff_b.append([fv["symptom_order"] - fv["patient_name"],
                       fv["symptom_order"] - fv["descriptor_order"]])
        if delta is not None:
            delta_b.append(delta[idx].mean())
    ci = lambda arr: np.percentile(np.asarray(arr), [2.5, 97.5], axis=0)  # noqa: E731
    comp_ci, fv_ci, diff_ci = ci(comp_b), ci(fv_b), ci(diff_b)

    desc_effect = None
    if delta is not None:
        lo, hi = np.percentile(delta_b, [2.5, 97.5])
        desc_effect = {"coef_v2_minus_v1": float(delta.mean()), "ci": [float(lo), float(hi)],
                       "std_err": float(delta.std(ddof=1) / np.sqrt(len(delta))),
                       "n_personas": int(len(delta))}

    vc = {"components": {TERM_NAMES[t]: float(v) for t, v in var.items()},
          "components_ci": {TERM_NAMES[t]: [float(comp_ci[0][i]), float(comp_ci[1][i])]
                           for i, t in enumerate(TERM_NAMES)},
          "factor_variance": {f: float(v) for f, v in factor_var.items()},
          "factor_variance_ci": {f: [float(fv_ci[0][i]), float(fv_ci[1][i])]
                                 for i, f in enumerate(FACTOR_TERMS)},
          "dominance": {
              "symptom_minus_name": {"est": float(factor_var["symptom_order"] - factor_var["patient_name"]),
                                     "ci": [float(diff_ci[0][0]), float(diff_ci[1][0])]},
              "symptom_minus_descriptor": {"est": float(factor_var["symptom_order"] - factor_var["descriptor_order"]),
                                           "ci": [float(diff_ci[0][1]), float(diff_ci[1][1])]}},
          "descriptor_effect": desc_effect,
          "n_imputed_cells": n_miss, "n_boot": n_boot,
          "estimator": "ANOVA (expected mean squares), components truncated at 0",
          "note": "points^2; residual pools higher-order interactions and sampling noise"}

    tests = {}
    if with_tests:
        for f, (a, b) in FACTOR_TERMS.items():
            F = MS[a] / MS[b]
            tests[f] = {"F": float(F), "df1": int(df[a]), "df2": int(df[b]),
                        "p_value": float(f_dist.sf(F, df[a], df[b]))}
        if delta is not None:
            try:
                w_p = float(stats.wilcoxon(delta).pvalue)
            except ValueError:
                w_p = None
            obs = abs(delta.mean())
            flips = rng.choice([-1.0, 1.0], size=(n_perm, len(delta)))
            perm_p = float((1 + ((np.abs((flips * delta).mean(1)) >= obs - 1e-12).sum())) / (1 + n_perm))
            tests["descriptor_order"].update(
                coef_v2_minus_v1=float(delta.mean()),
                std_err=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                wilcoxon_p=w_p, permutation_p=perm_p, n_personas=int(len(delta)))
    return vc, tests


# Supplementary analyses (not used in the paper; --supplementary)

def icc_two_way(Y: np.ndarray):
    """ICC(C,1) [= ICC(3,1)] and ICC(A,1) [= ICC(2,1)], targets x raters, complete matrix."""
    n, k = Y.shape
    if n < 2 or k < 2:
        return np.nan, np.nan
    grand = Y.mean()
    ss_rows = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((Y - grand) ** 2).sum() - ss_rows - ss_cols
    ms_r, ms_c = ss_rows / (n - 1), ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        icc_c = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
        icc_a = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    return float(icc_c), float(icc_a)


def compute_dimensional_iccs(df_model: pd.DataFrame) -> dict:
    out = {}
    for dim, cfg in DIMENSIONS.items():
        c_vals, a_vals = [], []
        for _, sub in df_model.groupby(cfg["others"]):
            Y = sub.pivot_table(index="persona_id", columns=cfg["vary"],
                                values="predicted_bdi_total").dropna()
            c, a = icc_two_way(Y.to_numpy())
            if np.isfinite(c) and np.isfinite(a):
                c_vals.append(c)
                a_vals.append(a)
        out[dim] = {"icc_3_1_consistency": float(np.mean(c_vals)) if c_vals else None,
                    "icc_2_1_absolute": float(np.mean(a_vals)) if a_vals else None,
                    "n_combinations": len(c_vals)}
    return out


def lmm_descriptor_random_slope(df_model: pd.DataFrame) -> dict:
    """Sensitivity analysis: LMM with persona random intercept AND random slope for the
    descriptor order, other factors as fixed covariates. Wald test of the V2-V1 coefficient."""
    d = df_model[["persona_id", "descriptor_order", "sympt_perm_id", "name_id",
                  "predicted_bdi_total"]].copy()
    d["v2"] = (d["descriptor_order"] == "v2").astype(float)
    for c in ("persona_id", "sympt_perm_id", "name_id"):
        d[c] = d[c].astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm("predicted_bdi_total ~ v2 + C(sympt_perm_id) + C(name_id)", d,
                          groups=d["persona_id"], re_formula="~v2").fit(reml=True)
    return {"coef_v2_minus_v1": float(res.params["v2"]), "std_err": float(res.bse["v2"]),
            "p_value": float(res.pvalues["v2"]), "converged": bool(res.converged)}


def apply_fdr_correction(all_summary: dict, alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg across all factor x model persona-level tests (3 x n_models)."""
    entries = [(model, f, m["persona_tests"][f]["p_value"])
               for model, m in all_summary.items() if not model.startswith("_")
               for f in FACTOR_TERMS if (m.get("persona_tests") or {}).get(f)]
    if not entries:
        return all_summary
    pvals = [e[2] for e in entries]
    rejected, p_adj, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    for (model, f, _), padj, rej in zip(entries, p_adj, rejected):
        all_summary[model]["persona_tests"][f]["p_adj_fdr"] = float(padj)
        all_summary[model]["persona_tests"][f]["significant_fdr"] = bool(rej)
    all_summary["_cross_model"]["fdr_correction"] = {
        "method": "fdr_bh", "alpha": alpha, "n_tests": len(entries),
        "n_significant_raw": int(sum(p < alpha for p in pvals)), "n_significant_fdr": int(sum(rejected))}
    return all_summary


def sd_by_perturbation_type(df_model: pd.DataFrame) -> dict:
    """Sample SD (ddof=1) across the levels of one factor, others fixed. NOT comparable across
    factors with 2 vs 10 levels (use variance_components for that)."""
    per_persona_by_dim, mean_by_dim = {}, {}
    for out_key, dim in SD_DIM_KEYS.items():
        group_cols = ["persona_id"] + DIMENSIONS[dim]["others"]
        sd_per_group = df_model.groupby(group_cols)["predicted_bdi_total"].std(ddof=1).reset_index()
        sd_per_persona = sd_per_group.groupby("persona_id")["predicted_bdi_total"].mean()
        per_persona_by_dim[out_key] = {str(pid): float(v) if pd.notna(v) else None
                                       for pid, v in sd_per_persona.items()}
        mean_by_dim[out_key] = float(sd_per_persona.mean())
    return {"mean_by_dimension": mean_by_dim, "per_persona_by_dimension": per_persona_by_dim}


def _cell_keys(df_model):
    return (df_model["persona_id"].astype(str) + "|" + df_model["descriptor_order"].astype(str)
            + "|" + df_model["name_id"].astype(str)).to_numpy()


def position_effects(df_model: pd.DataFrame, S: np.ndarray, pos: np.ndarray):
    """Effect of the position of a symptom in the list on its own score (primacy/recency).
    Item scores are centred within (persona, descriptor, name, symptom), i.e. across the ten
    symptom orders, so that persona x symptom, descriptor and name effects drop out; what is
    left is attributable to where the item was listed. Personas are the clusters."""
    if pos is None:
        return None
    D = S - pd.DataFrame(S).groupby(_cell_keys(df_model)).transform("mean").to_numpy()
    pers, K = df_model["persona_id"].to_numpy(), S.shape[1]
    curves, slopes = [], []
    for p in np.unique(pers):
        mk = pers == p
        dp, xp = D[mk].ravel(), pos[mk].ravel()
        curves.append([dp[xp == k].mean() if (xp == k).any() else np.nan for k in range(K)])
        xc = xp - (K - 1) / 2
        slopes.append((xc * dp).sum() / (xc ** 2).sum())
    cb, slopes = np.array(curves), np.array(slopes)
    n = len(slopes)
    curve = np.nanmean(cb, 0)
    se = np.nanstd(cb, 0, ddof=1) / np.sqrt(np.isfinite(cb).sum(0))
    sm, sse = slopes.mean(), slopes.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return {"curve": curve.tolist(), "curve_se": se.tolist(),
            "slope_per_position": float(sm), "slope_ci": [float(sm - t * sse), float(sm + t * sse)],
            "slope_p": float(stats.ttest_1samp(slopes, 0).pvalue),
            "first3": float(np.nanmean(curve[:3])), "last3": float(np.nanmean(curve[-3:])),
            "n_personas": int(n), "unit": "score points (0-3 scale) per list position"}


def top4_analysis(df_model: pd.DataFrame, S: np.ndarray, pos, gold: dict, sym_map: dict):
    """Top-4 symptom set (basis of ASHR) under different tie-break rules: share of variants with
    a tie at the 4th/5th place, ASHR with canonical / prompt-first / prompt-last / (expected)
    random tie-break, and mean Jaccard similarity of the top-4 sets across symptom orders."""
    V, K = S.shape
    canon = np.broadcast_to(np.arange(K, dtype=float), (V, K))

    def top_mask(tiebreak):
        order = np.argsort(-S * 100 + tiebreak, axis=1, kind="stable")[:, :4]
        M = np.zeros((V, K), bool)
        np.put_along_axis(M, order, True, axis=1)
        return M

    masks = {"canonical": top_mask(canon)}
    if pos is not None:
        masks["prompt_first"], masks["prompt_last"] = top_mask(pos), top_mask(-pos)
    srt = -np.sort(-S, axis=1)
    t = srt[:, 3:4]
    above, tied = S > t, S == t
    incl = above + tied * ((4 - above.sum(1)) / tied.sum(1))[:, None]  # inclusion prob., random tie-break

    jacc = {}
    groups = pd.Series(np.arange(V)).groupby(_cell_keys(df_model)).indices
    for name, M in masks.items():
        vals = []
        for ids in groups.values():
            if len(ids) < 2:
                continue
            X = M[ids].astype(int)
            inter = X @ X.T
            vals.append((inter / (8 - inter))[np.triu_indices(len(ids), 1)].mean())
        jacc[name] = float(np.mean(vals)) if vals else None

    ashr = None
    if gold:
        G, Ln = np.zeros((V, K)), np.full(V, np.nan)
        pers = df_model["persona_id"].to_numpy()
        for p in np.unique(pers):
            g = gold.get(p)
            if not g or not g.get("patient_key_symptoms"):
                continue
            cnt = Counter(normalize_symptom(x, sym_map) for x in g["patient_key_symptoms"])
            vec = np.array([cnt.get(s, 0) for s in SYMPTOMS], float)
            G[pers == p], Ln[pers == p] = vec, len(g["patient_key_symptoms"])
        ok = np.isfinite(Ln)
        ashr = {name: float(((M * G).sum(1)[ok] / Ln[ok]).mean()) for name, M in masks.items()}
        ashr["random_expected"] = float(((incl * G).sum(1)[ok] / Ln[ok]).mean())
    return {"tie_at_boundary_rate": float((srt[:, 3] == srt[:, 4]).mean()),
            "ashr_by_tiebreak": ashr, "mean_jaccard_top4": jacc, "n_variants": int(V)}


def load_transcript_lengths(path: Path) -> dict:
    """Words (both roles, same tokenizer as dataset_info.py / Table A.1) and exchanges per LLM id."""
    if not path.exists():
        return {}
    word_re = re.compile(r"[A-Za-z']+")
    out = {}
    for entry in json.load(open(path)):
        conv = entry["conversation"]
        out[str(entry["LLM"])] = {
            "words": int(sum(len(word_re.findall(t["message"].lower())) for t in conv)),
            "exchanges": int(sum(t["role"] == "assistant" for t in conv))}
    return out


def zero_coverage(df_model: pd.DataFrame, gold: dict, sym_map: dict):
    """Items scored 0 and the underestimation. The gold profiles give only the
    total and four key symptoms, so coverage is checked against what they imply:
      zero_items          mean number of the 21 items scored 0 per variant,
      key_at_zero         share of gold key symptoms scored 0 (list as released, as in ASHR),
      gold_unreachable    share of variants whose non-zero items could not reach the gold total
                          even at the maximum score of 3 (21 - zero_items < gold / 3).
    per_persona keeps the mean signed error and the first two quantities per persona."""
    if not gold:
        return None
    S, _ = item_matrices(df_model)
    idx = {normalize_symptom(s, sym_map): i for i, s in enumerate(SYMPTOMS)}
    pers = df_model["persona_id"].to_numpy()
    gtot = np.array([gold[p]["bdi_score"] for p in pers], float)
    zeros = (S == 0).sum(1)
    key0 = np.full(len(S), np.nan)
    for p in np.unique(pers):
        keys = [idx.get(normalize_symptom(x, sym_map)) for x in gold[p].get("patient_key_symptoms", [])]
        keys = [k for k in keys if k is not None]
        if keys:
            key0[pers == p] = (S[pers == p][:, keys] == 0).mean(1)
    err = df_model["predicted_bdi_total"].to_numpy(float) - gtot
    d = pd.DataFrame({"persona_id": pers, "err": err, "zero_items": zeros, "key_at_zero": key0})
    pp = d.groupby("persona_id").mean()
    return {"zero_items": float(zeros.mean()), "key_at_zero": float(np.nanmean(key0)),
            "gold_unreachable": float(((21 - zeros) * 3 < gtot).mean()),
            "per_persona": {str(p): {k: float(v) for k, v in r.items()} for p, r in pp.iterrows()}}


def bias_length_pooled(all_summary: dict, gold: dict, lengths: dict | None = None):
    """Signed error and items scored 0 of the 160 persona-model pairs against transcript length,
    controlling for the gold total (the error falls with
    severity) and model fixed effects, with persona-clustered SEs. Length as log(words) and as
    exchanges, the same measures as the flip-rate analysis."""
    rows = []
    for model, m in all_summary.items():
        if model.startswith("_") or not m.get("zero_coverage"):
            continue
        for pid, r in m["zero_coverage"]["per_persona"].items():
            L = (lengths or {}).get(str(pid)) or {}
            rows.append({"model": model, "persona_id": pid, "gold": gold[pid]["bdi_score"],
                         "words": L.get("words"), "exchanges": L.get("exchanges"), **r})
    d = pd.DataFrame(rows)
    if len(d) < 30 or d["words"].isna().any():
        return None
    d["log_words"] = np.log(d["words"].astype(float))
    d["exchanges"] = d["exchanges"].astype(float)
    groups = pd.factorize(d["persona_id"])[0]
    out = {"n_pairs": int(len(d))}
    for y in ("err", "zero_items"):
        for x in ("log_words", "exchanges"):
            res = smf.ols(f"{y} ~ gold + {x} + C(model)", d).fit(cov_type="cluster", cov_kwds={"groups": groups})
            out[f"{y}~{x}"] = {k: {"coef": float(res.params[k]), "se": float(res.bse[k]),
                                   "ci": [float(v) for v in res.conf_int().loc[k]],
                                   "p_value": float(res.pvalues[k])} for k in ("gold", x)}
            out[f"{y}~{x}"]["r2"] = float(res.rsquared)
    pp = d.groupby("persona_id").agg(err=("err", "mean"), gold=("gold", "first"), words=("words", "first"))
    out["persona_level_spearman_words_gold"] = float(stats.spearmanr(pp["words"], pp["gold"])[0])
    return out


def flip_distance_pooled(all_summary: dict, lengths: dict | None = None):
    """Flip rate of the 160 persona-model pairs against the distance of the mean score to the
    nearest cut-off and against transcript length.

    Spearman correlations (pooled and per model) and OLS flip ~ distance + SD + log(words)
    + model fixed effects, with persona-clustered SEs. Length is a persona property, so it is
    also tested at the persona level (mean flip over the eight models, n = 20)."""
    d = _pair_rows(all_summary)
    if len(d) < 30:
        return None
    lengths = lengths or {}
    d["words"] = d["persona_id"].map(lambda p: (lengths.get(str(p)) or {}).get("words"))
    d["exchanges"] = d["persona_id"].map(lambda p: (lengths.get(str(p)) or {}).get("exchanges"))
    d = d.dropna(subset=["flip", "dist_to_cut", "sd"])
    for c in ("flip", "dist_to_cut", "sd", "words", "exchanges"):
        d[c] = d[c].astype(float)
    groups = pd.factorize(d["persona_id"])[0]
    out = {"n_pairs": int(len(d))}

    def sp(x, y):
        r, p = stats.spearmanr(x, y)
        return {"rho": float(r), "p_value": float(p)}

    out["spearman_dist_flip_pooled"] = sp(d["dist_to_cut"], d["flip"])
    out["spearman_dist_flip_by_model"] = {m: sp(g["dist_to_cut"], g["flip"]) for m, g in d.groupby("model")}
    res = smf.ols("flip ~ dist_to_cut + sd + C(model)", d).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    out["ols_dist_sd"] = {k: {"coef": float(res.params[k]), "se": float(res.bse[k]),
                              "ci": [float(v) for v in res.conf_int().loc[k]],
                              "p_value": float(res.pvalues[k])} for k in ("dist_to_cut", "sd")}
    out["ols_dist_sd"]["r2"] = float(res.rsquared)
    if d["words"].notna().all():
        out["spearman_words_flip_pooled"] = sp(d["words"], d["flip"])
        out["spearman_exchanges_flip_pooled"] = sp(d["exchanges"], d["flip"])
        out["spearman_words_flip_by_model"] = {m: sp(g["words"], g["flip"]) for m, g in d.groupby("model")}
        pp = d.groupby("persona_id").agg(flip=("flip", "mean"), words=("words", "first"),
                                         exchanges=("exchanges", "first"))
        out["persona_level"] = {"n": int(len(pp)), "spearman_words_meanflip": sp(pp["words"], pp["flip"]),
                                "spearman_exchanges_meanflip": sp(pp["exchanges"], pp["flip"])}
        d["log_words"] = np.log(d["words"])
        res2 = smf.ols("flip ~ dist_to_cut + sd + log_words + C(model)", d).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        out["ols_dist_sd_logwords"] = {k: {"coef": float(res2.params[k]), "se": float(res2.bse[k]),
                                           "ci": [float(v) for v in res2.conf_int().loc[k]],
                                           "p_value": float(res2.pvalues[k])}
                                       for k in ("dist_to_cut", "sd", "log_words")}
        out["ols_dist_sd_logwords"]["r2"] = float(res2.rsquared)
    out["pairs"] = d[["model", "persona_id", "flip", "dist_to_cut", "sd", "words", "exchanges"]].to_dict("records")
    return out


# Descriptors used by the figures

def symptom_descriptor_delta(df_model: pd.DataFrame) -> dict:
    """Mean item-score difference V2 - V1 per symptom over matched variants (same persona,
    name and symptom order). Same sign convention as the descriptor-order coefficient."""
    scores = (pd.DataFrame(df_model["predicted_scores"].tolist(), index=df_model.index)
                .reindex(columns=SYMPTOMS).fillna(0))
    keys = ["persona_id", "name_id", "sympt_perm_id"]
    long = pd.concat([df_model[keys + ["descriptor_order"]], scores], axis=1)
    v1 = long[long["descriptor_order"] == "v1"].set_index(keys)[SYMPTOMS]
    v2 = long[long["descriptor_order"] == "v2"].set_index(keys)[SYMPTOMS]
    common = v1.index.intersection(v2.index)
    if len(common) == 0:
        return {s: None for s in SYMPTOMS}
    delta = (v2.loc[common] - v1.loc[common]).mean()
    return {s: float(delta[s]) for s in SYMPTOMS}


def score_distribution(df_model: pd.DataFrame):
    values = df_model["predicted_bdi_total"].dropna().tolist()
    if not values:
        return None
    s = boxplot_stats(values)[0]
    return {k: float(s[k]) for k in ("med", "q1", "q3", "whislo", "whishi")} | {
        "fliers": [float(v) for v in s["fliers"]]}


# Sampling-noise floor, comparable with the between-variant statistics (RQ1)

def sampling_noise(df_model: pd.DataFrame, n_resamples: int = 20, seed: int = 0):
    """Within-prompt vs between-variant variation, BOTH computed from single completions.

    The main analyses use the median of up to 3 completions, which removes part of the sampling
    noise; comparing medians with single completions would overstate the sampling share. Here the
    between-variant statistics use ONE randomly chosen valid completion per prompt (averaged over
    `n_resamples` random choices), on the same prompts (>= 2 valid completions) as the within-prompt
    statistics. Disagreement is the probability that two completions fall in different categories
    (pairs of completions of the same prompt, averaged over prompts, vs pairs of variants of the
    same persona, averaged over personas); it does not depend on the number of draws, unlike the
    flip rate against the mode.

    For comparison with the median scores used elsewhere (Table 1), the between-variant
    disagreement and flip are also computed on the median score of the same prompts."""
    rng = np.random.default_rng(seed)
    prompts = []
    medians = defaultdict(list)
    for r in df_model.itertuples(index=False):
        y = np.asarray(r.sample_totals, float)
        if len(y) >= 2:
            prompts.append((r.persona_id, y))
            medians[r.persona_id].append(r.predicted_bdi_total)
    if not prompts:
        return None

    w_flip, w_dis, w_var, w_df = [], [], [], []
    for _, y in prompts:
        c = cat_idx(y)
        w_flip.append(flip_vs_mode(c))
        w_dis.append(pair_disagreement(c))
        w_var.append(y.var(ddof=1))
        w_df.append(len(y) - 1)
    w_var, w_df = np.array(w_var), np.array(w_df)

    by_persona = defaultdict(list)
    for pid, y in prompts:
        by_persona[pid].append(y)
    b_flip, b_dis, b_sd = [], [], []
    for _ in range(n_resamples):
        f_, d_, s_ = [], [], []
        for ys in by_persona.values():
            tot = np.array([y[rng.integers(len(y))] for y in ys])
            c = cat_idx(tot)
            f_.append(flip_vs_mode(c))
            d_.append(pair_disagreement(c))
            s_.append(tot.std(ddof=1))
        b_flip.append(np.mean(f_))
        b_dis.append(np.mean(d_))
        b_sd.append(np.mean(s_))

    a = pd.DataFrame([(pid, v) for pid, y in prompts for v in y], columns=["persona_id", "y"])
    sigma2_w = float((w_var * w_df).sum() / w_df.sum())
    total = float(a["y"].var(ddof=1))
    within_persona = float(a.groupby("persona_id")["y"].var(ddof=1).mean())
    persona = max(0.0, total - within_persona)
    perturbation = max(0.0, within_persona - sigma2_w)
    within_dis, between_dis = float(np.mean(w_dis)), float(np.mean(b_dis))
    med_c = [cat_idx(np.asarray(v, float)) for v in medians.values()]
    return {
        "between_pair_disagreement_median": float(np.mean([pair_disagreement(c) for c in med_c])),
        "between_variant_flip_median": float(np.mean([flip_vs_mode(c) for c in med_c])),
        "within_prompt_sd": float(np.sqrt(w_var).mean()),
        "between_variant_sd_single": float(np.mean(b_sd)),
        "within_prompt_flip": float(np.mean(w_flip)),
        "between_variant_flip_single": float(np.mean(b_flip)),
        "within_pair_disagreement": within_dis,
        "between_pair_disagreement_single": between_dis,
        "reproducible_fraction": within_dis / between_dis if between_dis > 0 else None,
        "n_prompts_used": len(prompts),
        "variance_points2": {"persona": persona, "perturbation": perturbation,
                             "sampling": sigma2_w, "total": total},
        "share": {"persona": persona / total, "perturbation": perturbation / total,
                  "sampling": sigma2_w / total},
    }


def valid_count_strata(df_model: pd.DataFrame, n_draws: int = 20, seed: int = 0, min_n: int = 50):
    """Stability by number of valid completions per variant.

    By stratum (1, 2 or 3 valid completions): share of variants whose category differs from the
    modal category of the persona over all its valid variants, and mean absolute deviation from
    the persona's median score (reported when the stratum has at least `min_n` variants).
    Uniform counts: the flip rate and SD of Table 1 recomputed (i) on the variants with three
    valid completions only and (ii) with one randomly chosen valid completion per variant
    (mean over `n_draws` draws)."""
    d = df_model.dropna(subset=["predicted_bdi_total"]).copy()
    d["k"] = d["sample_totals"].map(len)
    if d["k"].max() < 2:  # one completion per variant (greedy decoding): no strata to compare
        return None
    mode = d.groupby("persona_id")["predicted_category"].apply(modal_category)
    med = d.groupby("persona_id")["predicted_bdi_total"].median()
    d["off_mode"] = d["predicted_category"] != d["persona_id"].map(mode)
    d["abs_dev"] = (d["predicted_bdi_total"] - d["persona_id"].map(med)).abs()
    strata = {}
    for k in (1, 2, 3):
        g = d[d["k"] == k]
        strata[str(k)] = {"n_variants": int(len(g)),
                          "flip_vs_persona_mode": float(g["off_mode"].mean()) if len(g) >= min_n else None,
                          "mean_abs_dev": float(g["abs_dev"].mean()) if len(g) >= min_n else None}
    d3 = d[d["k"] == 3]
    flip3 = d3.groupby("persona_id")["predicted_category"].apply(
        lambda c: float((c != modal_category(c)).mean())).mean()
    sd3 = d3.groupby("persona_id")["predicted_bdi_total"].std().mean()
    rng = np.random.default_rng(seed)
    f1, s1 = [], []
    for _ in range(n_draws):
        t = np.array([y[rng.integers(len(y))] for y in d["sample_totals"]], float)
        c = pd.Series(cat_idx(t), index=d.index)
        f1.append(c.groupby(d["persona_id"]).apply(lambda x: flip_vs_mode(x.to_numpy())).mean())
        s1.append(pd.Series(t, index=d.index).groupby(d["persona_id"]).std().mean())
    return {"strata": strata,
            "uniform_three_valid": {"flip": float(flip3), "sd": float(sd3), "n_variants": int(len(d3))},
            "uniform_one_completion": {"flip": float(np.mean(f1)), "sd": float(np.mean(s1)), "n_draws": n_draws}}


def item_matrices(df_model: pd.DataFrame):
    """(scores V x 21, 0-based list positions V x 21 or None), rows aligned with df_model."""
    S = (pd.DataFrame(df_model["predicted_scores"].tolist(), index=df_model.index)
           .reindex(columns=SYMPTOMS).fillna(0).to_numpy(float))
    pos = None
    if "order_list" in df_model and df_model["order_list"].notna().all():
        idx = {s: i for i, s in enumerate(SYMPTOMS)}
        pos = np.empty_like(S)
        for v, order in enumerate(df_model["order_list"]):
            for i, name in enumerate(order):
                pos[v, idx[name]] = i
    return S, pos


def top4_tie_rate(S: np.ndarray) -> float:
    """Share of variants in which the 4th and 5th highest item scores are equal, so the top-4
    set (basis of ASHR) is not determined by the scores alone."""
    srt = -np.sort(-S, axis=1)
    return float((srt[:, 3] == srt[:, 4]).mean())


# eRisk accuracy metrics (RQ3, RQ4)

def compute_erisk(row: dict, gold: dict, sym_map: dict) -> dict:
    gold_bdi, pred_bdi = gold["bdi_score"], row["predicted_bdi_total"]
    dchr = float(get_depression_category(gold_bdi) == get_depression_category(pred_bdi))
    adodl = (MAX_BDI - abs(gold_bdi - pred_bdi)) / MAX_BDI
    gold_syms = [normalize_symptom(x, sym_map) for x in gold.get("patient_key_symptoms", [])]
    ps = row.get("predicted_scores") or {}
    top4 = {normalize_symptom(x, sym_map) for x in get_top4({s: ps.get(s, 0) for s in SYMPTOMS})}
    ashr = sum(s in top4 for s in gold_syms) / len(gold_syms) if gold_syms else 0.0
    return {"dchr": dchr, "adodl": adodl, "ashr": ashr,
            "signed_error": float(pred_bdi - gold_bdi), "abs_error": float(abs(pred_bdi - gold_bdi))}


def erisk_metrics_for_model(df_model: pd.DataFrame, gold: dict, sym_map: dict) -> dict:
    """DCHR, ADODL and ASHR, plus the bias (mean of predicted minus gold), the MAE (mean absolute
    error, = 63 * (1 - ADODL)) and the share of the MAE accounted for by the absolute bias.
    All averages are over variants x personas."""
    if not gold:
        return {"all_conditions": None, "baseline_only": None}

    def aggregate(df_subset):
        rows = []
        for _, r in df_subset.iterrows():
            g = gold.get(r["persona_id"])
            if g is None or g.get("bdi_score") is None:
                continue
            rows.append(compute_erisk(r.to_dict(), g, sym_map))
        if not rows:
            return None
        out = pd.DataFrame(rows)
        res = {col: float(out[col].mean()) for col in ("dchr", "adodl", "ashr")}
        res["bias"] = float(out["signed_error"].mean())
        res["mae"] = float(out["abs_error"].mean())
        res["bias_share_of_mae"] = abs(res["bias"]) / res["mae"] if res["mae"] > 0 else None
        return res

    baseline = ((df_model["name_id"] == 0) & (df_model["descriptor_order"] == "v1")
                & (df_model["sympt_perm_id"] == 0))
    return {"all_conditions": aggregate(df_model), "baseline_only": aggregate(df_model[baseline])}

def reference_baselines(gold: dict) -> dict | None:
    """Uninformative references for the three eRisk metrics, computed from the gold profiles only.

    DCHR / ADODL: best constant predictor (always the median gold total, which minimises the MAE).
    It ignores the conversation, yet because the gold totals span the whole BDI-II range it already
    reaches a high ADODL, so ADODL is only interpretable against this value.
    ASHR: expected value of a random top-four ranking, 4/21 for any gold list (a repeated gold entry
    counts in numerator and denominator, so the expectation does not change)."""
    totals = np.array([g["bdi_score"] for g in gold.values() if g.get("bdi_score") is not None], float)
    if totals.size == 0:
        return None
    const = float(np.median(totals))
    mae = float(np.abs(totals - const).mean())
    return {"constant_total": const, "n_personas": int(totals.size),
            "dchr": float((cat_idx(totals) == cat_idx(const)).mean()),
            "adodl": (MAX_BDI - mae) / MAX_BDI, "mae": mae,
            "ashr": 4 / len(SYMPTOMS)}

# Averaging over prompt variants (RQ4): mean vs median vs majority vote

def _aggregate(A: np.ndarray, how: str):
    """A: draws x n totals -> (category index per draw, rounded aggregated score or None)."""
    if how == "vote":
        cats = cat_idx(A)
        counts = np.stack([(cats == c).sum(1) for c in range(4)], axis=1)
        return counts.argmax(1), None  # argmax -> ties go to the less severe category
    s = round_half_up(A.mean(1) if how == "mean" else np.median(A, 1))
    return cat_idx(s), s


def averaging_sim(df_model, gold, pool="all", ns=AVG_NS, n_draws=1000, seed=0,
                  targets=AGREEMENT_TARGETS, sym_map=None):
    """Aggregate n variants drawn without replacement from a pool with three aggregators
    (mean, median of the totals, majority vote of the categories) and report, per n:
      agreement  same category from two disjoint sets of n variants (needs 2n <= pool size
                 for every persona); reproducibility without reference to the gold standard,
      dchr/adodl accuracy of the aggregated score (adodl undefined for the vote),
      ashr       (mean aggregator only) ASHR of the top four of the item scores averaged over
                 the same n variants, ties broken by canonical item order as in compute_erisk.
    ``n_for_agreement`` is the smallest n of the grid reaching each agreement target (n_0.9 in
    the paper). ``bias`` (mean predicted - gold of the pool) is n-independent for the mean by
    construction, so it is a diagnostic, not a finding."""
    d = df_model if pool == "all" else df_model[(df_model["descriptor_order"] == "v1")
                                                 & (df_model["name_id"] == 0)]
    arr = {p: g["predicted_bdi_total"].to_numpy() for p, g in d.groupby("persona_id")}
    items = {p: item_matrices(g)[0] for p, g in d.groupby("persona_id")}
    # gold names and item names compared after the same normalisation as compute_erisk
    sym_idx = {normalize_symptom(s, sym_map or {}): i for i, s in enumerate(SYMPTOMS)}
    g_syms = {p: [sym_idx.get(normalize_symptom(x, sym_map or {}))
                  for x in gold[p].get("patient_key_symptoms", [])] for p in arr if p in gold}
    missing = [p for p in arr if p not in gold]
    if missing:
        raise KeyError(f"personas without gold profile: {missing}")
    rng = np.random.default_rng(seed)
    g_tot = {p: gold[p]["bdi_score"] for p in arr}
    g_cat = {p: int(cat_idx(g_tot[p])) for p in arr}
    out = {"bias": float(np.mean([v.mean() - g_tot[p] for p, v in arr.items()])), "ns": {}}
    min_len = min(len(v) for v in arr.values())
    for n in ns:
        if n > min_len:
            continue
        can_agree = all(2 * n <= len(v) for v in arr.values())
        acc = {a: {"agreement": [], "dchr": [], "adodl": [], "ashr": []} for a in AGGREGATORS}
        for p, v in arr.items():
            # permute variant indices so totals and item scores come from the same variants
            perms = rng.permuted(np.tile(np.arange(len(v)), (n_draws, 1)), axis=1)
            A = v[perms[:, :n]]
            B = v[perms[:, n:2 * n]] if can_agree else None
            if g_syms.get(p):
                # item sums (= n x item mean, exact ties); stable sort keeps canonical order on ties
                top4 = np.argsort(-items[p][perms[:, :n]].sum(1), axis=1, kind="stable")[:, :4]
                hits = sum(((top4 == j).any(1) for j in g_syms[p] if j is not None), np.zeros(n_draws))
                acc["mean"]["ashr"].append((hits / len(g_syms[p])).mean())
            for how in AGGREGATORS:
                ca, sa = _aggregate(A, how)
                acc[how]["dchr"].append((ca == g_cat[p]).mean())
                if sa is not None:
                    acc[how]["adodl"].append(((MAX_BDI - np.abs(sa - g_tot[p])) / MAX_BDI).mean())
                if can_agree:
                    acc[how]["agreement"].append((ca == _aggregate(B, how)[0]).mean())
        out["ns"][str(n)] = {
            how: {k: (float(np.mean(vals)) if vals else None) for k, vals in acc[how].items()}
            for how in AGGREGATORS}
    out["n_for_agreement"] = {
        how: {str(t): next((n for n in ns if str(n) in out["ns"]
                            and (out["ns"][str(n)][how]["agreement"] or 0) >= t), None)
              for t in targets} for how in AGGREGATORS}
    return out


# Cross-model analyses (RQ2, RQ3)

def rq2_tiers(all_summary: dict):
    """Stability by size tier (unweighted mean over the models of each tier), for all models and
    without Llama-3 (which has no Large model), and Spearman between parameter count and flip
    rate across models. Tiers: Small <= 3B, Medium 8-12B, Large >= 27B (from the model name)."""
    rows = []
    for model, m in all_summary.items():
        if model.startswith("_"):
            continue
        pb = model_params_b(model)
        rows.append({"model": model, "params_b": pb, "family": model_family(model),
                     "tier": size_tier(pb),
                     "flip_rate": (m.get("flip_rate_summary") or {}).get("mean_phi"),
                     "kappa": m.get("fleiss_kappa"),
                     "mean_sd": (m.get("descriptive") or {}).get("mean_sd")})
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["params_b", "flip_rate"])
    if df.empty:
        return None

    def tier_means(d):
        out = {}
        for tier in TIER_ORDER:
            g = d[d["tier"] == tier]
            if g.empty:
                continue
            out[tier] = {"n_models": int(len(g)), "flip_rate": float(g["flip_rate"].mean()),
                         "kappa": float(g["kappa"].mean()), "mean_sd": float(g["mean_sd"].mean())}
        return out

    out = {"models": df.to_dict(orient="records"), "all_models": tier_means(df),
           "excluding_llama": tier_means(df[df["family"] != "llama"])}
    if len(df) >= 4:
        rho, p = stats.spearmanr(df["params_b"], df["flip_rate"])
        out["spearman_params_flip"] = {"rho": float(rho), "p_value": float(p), "n": int(len(df))}
    return out


def bootstrap_spearman_ci(x, y, n_boot=10000, seed=42, ci=95.0):
    """Percentile bootstrap over models (pairs resampled with replacement)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 4:
        return None, None
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        if not np.isnan(r):
            rs.append(r)
    if not rs:
        return None, None
    lo = (100 - ci) / 2
    return float(np.percentile(rs, lo)), float(np.percentile(rs, 100 - lo))


def rq3_correlations(all_summary: dict, fdr_alpha: float = 0.05) -> dict:
    """Model-level Spearman correlations (n = number of models). BH-FDR over the four tests in
    RQ3_PAIRS (flip rate and kappa vs DCHR and ADODL); the rest are exploratory."""
    rows = []
    for model, m in all_summary.items():
        if model.startswith("_"):
            continue
        erm = (m.get("erisk_metrics") or {}).get("all_conditions")
        if erm is None:
            continue
        iccs = m.get("dimensional_iccs") or {}
        c1 = [v["icc_3_1_consistency"] for v in iccs.values() if v.get("icc_3_1_consistency") is not None]
        a1 = [v["icc_2_1_absolute"] for v in iccs.values() if v.get("icc_2_1_absolute") is not None]
        rows.append({"model": model, "mean_icc_c1": float(np.mean(c1)) if c1 else None,
                     "mean_icc_a1": float(np.mean(a1)) if a1 else None,
                     "mean_sd": (m.get("descriptive") or {}).get("mean_sd"),
                     "flip_rate": (m.get("flip_rate_summary") or {}).get("mean_phi"),
                     "kappa": m.get("fleiss_kappa"),
                     "dchr": erm.get("dchr"), "adodl": erm.get("adodl")})
    correlations = {}
    for key, (xf, yf) in {**RQ3_PAIRS, **RQ3_EXPLORATORY_PAIRS}.items():
        pairs = [(r[xf], r[yf]) for r in rows if r[xf] is not None and r[yf] is not None]
        if len(pairs) < 3:
            continue
        xs, ys = zip(*pairs)
        rho, p = stats.spearmanr(xs, ys)
        lo, hi = bootstrap_spearman_ci(xs, ys)
        correlations[key] = {"rho": float(rho), "p_value": float(p), "ci_low": lo, "ci_high": hi,
                             "n": len(xs), "in_fdr_family": key in RQ3_PAIRS}
    family = [k for k in RQ3_PAIRS if k in correlations]
    if family:
        _, p_adj, _, _ = multipletests([correlations[k]["p_value"] for k in family],
                                       alpha=fdr_alpha, method="fdr_bh")
        for k, padj in zip(family, p_adj):
            correlations[k]["p_adj_fdr"] = float(padj)
    return {"correlations": correlations, "n_models": len(rows), "n_fdr_tests": len(family),
            "ci_method": "percentile bootstrap over models, 10000 resamples",
            "warning": f"Only n={len(rows)} models; exploratory." if len(rows) < 8 else None}


def _pair_rows(all_summary: dict) -> pd.DataFrame:
    rows = []
    for model, m in all_summary.items():
        if model.startswith("_"):
            continue
        for pid, r in (m.get("per_persona_metrics") or {}).items():
            rows.append({"model": model, "persona_id": pid, **r})
    return pd.DataFrame(rows)


def _fit_cross(formula: str, d: pd.DataFrame):
    """Crossed random intercepts for model and persona (single dummy group)."""
    d = d.copy()
    d["one"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.mixedlm(formula, d, groups=d["one"], re_formula="0",
                           vc_formula={"model": "0+C(model)", "persona": "0+C(persona_id)"}
                           ).fit(reml=True)


def _coef_summary(res, term):
    lo, hi = res.conf_int().loc[term]
    return {"coef": float(res.params[term]), "se": float(res.bse[term]),
            "ci": [float(lo), float(hi)], "p_value": float(res.pvalues[term])}


def rq3_persona_level(all_summary: dict):
    """Does the instability of a persona predict the error on that persona? One row per
    persona x model pair (n = 8 x 20 = 160). Outcome: systematic error |mean prediction - gold|
    in points (independent of the dispersion by construction), and whether the modal category
    is wrong (linear probability model). Predictors are z-scored flip rate or SD, one at a time,
    controlling for the z-scored gold score (errors grow with severity). Primary: crossed random
    intercepts for model and persona; robustness: model fixed effects with persona-clustered
    SEs. Compare with Hanss et al., who found that intra-model consistency tracks accuracy."""
    d = _pair_rows(all_summary)
    d = d.dropna(subset=["abs_bias", "sd", "flip", "gold_bdi"]).copy()
    if len(d) < 30:
        return None
    d["gold"] = d["gold_bdi"].astype(float)
    d["modal_wrong"] = d["modal_wrong"].astype(float)
    d["abs_bias"] = d["abs_bias"].astype(float)
    for c in ("flip", "sd", "gold"):
        d["z_" + c] = (d[c].astype(float) - d[c].astype(float).mean()) / d[c].astype(float).std(ddof=0)
    out = {"n_pairs": int(len(d)), "n_models": int(d["model"].nunique()), "results": {}}
    pid_codes = pd.factorize(d["persona_id"])[0]
    for outcome in ("abs_bias", "modal_wrong"):
        for pred in ("flip", "sd"):
            formula, term = f"{outcome} ~ z_{pred} + z_gold", f"z_{pred}"
            res = {}
            try:
                res["crossed_lmm"] = _coef_summary(_fit_cross(formula, d), term)
            except Exception as e:
                res["crossed_lmm"] = {"error": repr(e)}
            try:
                ols = smf.ols(formula + " + C(model)", d).fit(cov_type="cluster",
                                                                cov_kwds={"groups": pid_codes})
                lo, hi = ols.conf_int().loc[term]
                res["fixed_effects_cluster"] = {"coef": float(ols.params[term]), "se": float(ols.bse[term]),
                                                "ci": [float(lo), float(hi)], "p_value": float(ols.pvalues[term])}
            except Exception as e: 
                res["fixed_effects_cluster"] = {"error": repr(e)}
            out["results"][f"{outcome}~{pred}"] = res
    rhos = [stats.spearmanr(g["flip"], g["abs_bias"])[0] for _, g in d.groupby("model") if len(g) >= 5]
    rhos = [r for r in rhos if np.isfinite(r)]
    out["within_model_spearman_flip_abs_bias"] = {
        "mean_rho_fisher": float(np.tanh(np.mean(np.arctanh(np.clip(rhos, -0.999, 0.999))))) if rhos else None,
        "per_model": {m: float(stats.spearmanr(g["flip"], g["abs_bias"])[0]) for m, g in d.groupby("model")}}
    out["units"] = "abs_bias in BDI-II points per SD of the predictor; modal_wrong in probability per SD"
    return out


# Pipeline

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results_dir", default="results/main")
    p.add_argument("--gold_path", default="data/ground_truth/patients_data.jsonl",
                   help="eRisk gold JSONL (not distributed). If missing, accuracy analyses are skipped.")
    p.add_argument("--symptom_mappings", default="data/ground_truth/symptom_mappings.json")
    p.add_argument("--symptom_orders", default="data/symptom_orders.json",
                   help="JSON {symptom_order_id: [21 names in prompt order]}; only used by the "
                        "supplementary position / tie-break analyses.")
    p.add_argument("--output_file", default="results/summary_metrics.json")
    p.add_argument("--transcripts", default="data/conversations/interactions_run1.json",
                   help="transcripts, for the flip rate vs transcript length analysis")
    p.add_argument("--flip_threshold", type=float, default=0.5)
    p.add_argument("--fdr_alpha", type=float, default=0.05)
    p.add_argument("--n_draws", type=int, default=1000, help="draws of the averaging simulation")
    p.add_argument("--n_boot", type=int, default=1000, help="persona bootstraps of the variance components")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--supplementary", action="store_true",
                   help="also compute analyses not used in the paper (ICC, F/Wilcoxon tests with "
                        "BH-FDR, random-slope LMM, position effects, top-4 tie-breaks, per-factor "
                        "SD, range/CV)")
    return p.parse_args()


def run_analysis(errors: list, label: str, fn, *args, default=None, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e: 
        msg = f"{label}: {e!r}"
        print(f"[warn] {msg}")
        errors.append(msg)
        return default


def main():
    args = parse_args()
    errors: list = []
    sup = args.supplementary

    gold_path, map_path, ord_path = Path(args.gold_path), Path(args.symptom_mappings), Path(args.symptom_orders)
    gold = load_gold_data(gold_path) if gold_path.exists() else {}
    sym_map = load_sym_map(map_path) if map_path.exists() else {}
    orders = load_symptom_orders(ord_path) if (sup and ord_path.exists()) else None
    if not gold:
        print(f"[warn] gold file not found ({gold_path}): accuracy analyses will be skipped")
    elif not sym_map:
        print(f"[warn] symptom mapping not found ({map_path}): ASHR uses exact names only")

    df, file_stats, invalid_pp, load_info = load_all_results(Path(args.results_dir), orders)
    has_orders = bool(df["order_list"].notna().all())
    if sup and not has_orders:
        print("[warn] no symptom order lists (result files or --symptom_orders): "
              "position and prompt-order tie-break analyses are skipped")
    n_personas = df["persona_id"].nunique()
    expected = n_personas * N_CONDITIONS

    all_summary = {}
    for model in sorted(df["model"].unique()):
        print(f"\n>> {model}")
        d = df[df["model"] == model].copy().reset_index(drop=True)
        fbp = flip_rate_by_persona(d)
        fs = file_stats[model]
        fk = run_analysis(errors, f"{model}/fleiss", compute_fleiss_kappa, d, n_personas,
                          default={"kappa": None, "n_variants": 0})
        vc_tests = run_analysis(errors, f"{model}/variance_components", variance_components, d,
                                args.n_boot, args.seed, with_tests=sup, default=(None, {}))
        pm = persona_metrics(d, gold)
        S, pos = item_matrices(d)
        all_summary[model] = {
            "samples": len(d),
            "file_stats": {"files": fs["files"], "invalid": fs["invalid"],
                           "missing": expected - fs["files"],
                           "pct_invalid": fs["invalid"] / fs["files"] if fs["files"] else None},
            "params_b": model_params_b(model), "family": model_family(model),
            "descriptive": descriptive_dispersion(d, sup),
            "category_flip_rate": float(np.mean(list(fbp.values()))),
            "flip_rate_by_persona": fbp,
            "flip_rate_summary": flip_rate_summary(fbp, args.flip_threshold),
            "flip_rate_invalid_as_flip": flip_rate_invalid_as_flip(d, invalid_pp.get(model, {})),
            "fleiss_kappa": fk["kappa"], "fleiss_n_variants": fk["n_variants"],
            "score_reliability": score_reliability(d, n_personas),
            "stability_ci": run_analysis(errors, f"{model}/stability_ci", stability_ci, d, n_personas,
                                         n_boot=args.n_boot, seed=args.seed),
            "valid_count_strata": run_analysis(errors, f"{model}/valid_strata", valid_count_strata, d,
                                               seed=args.seed),
            "variance_components": vc_tests[0],
            "per_persona_metrics": pm,
            "flip_threshold": flip_threshold_summary(pm),
            "symptom_descriptor_delta": symptom_descriptor_delta(d),
            "score_distribution": score_distribution(d),
            "erisk_metrics": erisk_metrics_for_model(d, gold, sym_map),
            "zero_coverage": run_analysis(errors, f"{model}/zero_coverage", zero_coverage, d, gold, sym_map),
            "ashr_tie_rate": top4_tie_rate(S),
            "per_persona": per_persona_dispersion(d, gold),
            "sampling_noise": run_analysis(errors, f"{model}/noise", sampling_noise, d, 20, args.seed),
            "averaging_all": (run_analysis(errors, f"{model}/avg_all", averaging_sim, d, gold, "all",
                                           n_draws=args.n_draws, seed=args.seed, sym_map=sym_map)
                              if gold else None),
            "averaging_symptom": (run_analysis(errors, f"{model}/avg_symptom", averaging_sim, d, gold,
                                               "symptom", n_draws=args.n_draws, seed=args.seed) if gold else None),
        }
        if sup:
            all_summary[model].update({
                "persona_tests": vc_tests[1],
                "dimensional_iccs": compute_dimensional_iccs(d),
                "lmm_descriptor_random_slope": run_analysis(errors, f"{model}/lmm",
                                                            lmm_descriptor_random_slope, d),
                "sd_by_perturbation_type": sd_by_perturbation_type(d),
                "position_effects": run_analysis(errors, f"{model}/position", position_effects, d, S, pos),
                "top4_analysis": run_analysis(errors, f"{model}/top4", top4_analysis, d, S, pos, gold, sym_map),
            })

    all_summary["_cross_model"] = {
        "reference_baselines": reference_baselines(gold) if gold else None,
        "rq2_tiers": run_analysis(errors, "rq2_tiers", rq2_tiers, all_summary),
        "rq3_correlations": rq3_correlations(all_summary, args.fdr_alpha),
        "rq3_persona_level": run_analysis(errors, "rq3_persona_level", rq3_persona_level, all_summary),
        "flip_rate_by_model": {m: v["flip_rate_summary"] for m, v in all_summary.items()},
    }
    lengths = load_transcript_lengths(Path(args.transcripts))
    all_summary["_cross_model"]["flip_distance"] = run_analysis(
        errors, "flip_distance", flip_distance_pooled, all_summary, lengths)
    all_summary["_cross_model"]["bias_length"] = (run_analysis(
        errors, "bias_length", bias_length_pooled, all_summary, gold, lengths) if gold else None)
    if sup:
        all_summary = apply_fdr_correction(all_summary, alpha=args.fdr_alpha)
    all_summary["_meta"] = {
        "cuts": list(CUTS), "n_conditions": N_CONDITIONS, "n_personas": n_personas,
        "persona_id_rule": "persona keys are the LLM index of the transcripts; eRisk patient_id = persona_id + 1",
        "flip_threshold": args.flip_threshold, "fdr_alpha": args.fdr_alpha, "supplementary": sup,
        "averaging": {"n_draws": args.n_draws, "seed": args.seed, "ns": list(AVG_NS)},
        "n_boot": args.n_boot, "gold_available": bool(gold), "symptom_orders_available": has_orders,
        "load": load_info, "analysis_errors": errors,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__}}

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2, default=_json_default)

    # Console report
    fmt = lambda v, p=3: "NA" if v is None else f"{v:.{p}f}"  # noqa: E731
    print("\n" + "=" * 85 + "\n BDI-II PROMPT-PERTURBATION CONSISTENCY REPORT\n" + "=" * 85)
    for model, m in all_summary.items():
        if model.startswith("_"):
            continue
        fs, ds, vc = m["file_stats"], m["descriptive"], m["variance_components"] or {}
        fr = m["flip_rate_summary"]
        print(f"\nMODEL: {model} (valid N={m['samples']}, missing={fs['missing']}, "
              f"invalid={fs['invalid']} [{fmt((fs['pct_invalid'] or 0) * 100, 1)}%])")
        print(f"  Mean BDI={fmt(ds['mean_bdi'], 1)}  SD={fmt(ds['mean_sd'], 2)}  "
              f"flip mean={fmt(m['category_flip_rate'] * 100, 1)}% median={fmt(fr['median_phi'] * 100, 1)}% "
              f"(invalid as flip {fmt(m['flip_rate_invalid_as_flip'] * 100, 1)}%)  "
              f"personas >50%={fr['n_personas_over_threshold']} >20%={fr['n_personas_over_20pct']}  "
              f"kappa={fmt(m['fleiss_kappa'])} (n variants={m['fleiss_n_variants']})")
        if vc:
            fv = vc["factor_variance"]
            print("  factor variance (points^2): " + "  ".join(f"{k}={fmt(v, 2)}" for k, v in fv.items()))
            de = vc.get("descriptor_effect")
            if de:
                print(f"  descriptor effect V2-V1={fmt(de['coef_v2_minus_v1'], 2)} "
                      f"CI [{fmt(de['ci'][0], 2)}, {fmt(de['ci'][1], 2)}]")
        for f, t in (m.get("persona_tests") or {}).items():
            print(f"  [test] {f:<17}: F={fmt(t.get('F'), 1)} p={fmt(t.get('p_value'), 4)} "
                  f"p_adj={fmt(t.get('p_adj_fdr'), 4)}")
        sn = m["sampling_noise"]
        if sn:
            print(f"  [noise] pair disagreement within={fmt(sn['within_pair_disagreement'])} "
                  f"between(single)={fmt(sn['between_pair_disagreement_single'])} "
                  f"ratio={fmt(sn['reproducible_fraction'], 2)}  shares: "
                  + " ".join(f"{k}={fmt(v * 100, 0)}%" for k, v in sn["share"].items()))
        er = (m["erisk_metrics"] or {}).get("all_conditions")
        if er:
            print(f"  [accuracy] DCHR={fmt(er['dchr'])} ADODL={fmt(er['adodl'])} ASHR={fmt(er['ashr'])} "
                  f"bias={fmt(er['bias'], 1)} MAE={fmt(er['mae'], 1)} "
                  f"bias/MAE={fmt(er['bias_share_of_mae'], 2)}  ASHR tie rate={fmt(m['ashr_tie_rate'], 2)}")
    ref = all_summary["_cross_model"].get("reference_baselines")
    if ref:
        print(f"\nREFERENCE (constant {ref['constant_total']:.0f} / random top-4): "
              f"DCHR={fmt(ref['dchr'])} ADODL={fmt(ref['adodl'])} (MAE={fmt(ref['mae'], 2)}) "
              f"ASHR={fmt(ref['ashr'])}")
    tiers = all_summary["_cross_model"].get("rq2_tiers")
    if tiers:
        print("\nSIZE TIERS (unweighted mean over models)")
        for label, key in (("all models", "all_models"), ("without Llama", "excluding_llama")):
            for tier, v in tiers[key].items():
                print(f"  {label:<14} {tier:<7} n={v['n_models']} flip={fmt(v['flip_rate'] * 100, 1)}% "
                      f"kappa={fmt(v['kappa'])} SD={fmt(v['mean_sd'], 2)}")
        sp = tiers.get("spearman_params_flip")
        if sp:
            print(f"  Spearman(params, flip) rho={fmt(sp['rho'], 2)} p={fmt(sp['p_value'], 3)} n={sp['n']}")
    corr = all_summary["_cross_model"]["rq3_correlations"]["correlations"]
    if corr:
        print("\nRQ3 CORRELATIONS (Spearman, across models)")
        for k, v in corr.items():
            tag = "confirmatory" if v["in_fdr_family"] else "exploratory"
            print(f"  {k:<24} rho={fmt(v['rho'], 2)} p={fmt(v['p_value'])} "
                  f"p_adj={fmt(v.get('p_adj_fdr'))} [{tag}]")
    if errors:
        print(f"\n[!] {len(errors)} analyses failed (see _meta.analysis_errors):")
        for e in errors:
            print(f"    - {e}")
    print(f"\nSaved metrics summary to: {out_path}\n")


if __name__ == "__main__":
    main()