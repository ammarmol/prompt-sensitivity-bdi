import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.cbook as cbook
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter

# Constants

N_VARIANTS = 200
FAMILY_ORDER = ["Gemma-3", "Llama-3", "Qwen-3.5"]
FAMILY_COLORS = {"Gemma-3": "#1f4e8c", "Llama-3": "#c0622a", "Qwen-3.5": "#2e8b57"}
TIER_LINESTYLES = {"Small": ":", "Medium": "--", "Large": "-"}

BDI_SYMPTOMS = [
    "Sadness", "Pessimism", "Past failure", "Loss of pleasure", "Guilty feelings",
    "Punishment feelings", "Self-dislike", "Self-criticalness",
    "Suicidal thoughts or wishes", "Crying", "Agitation", "Loss of interest",
    "Indecisiveness", "Worthlessness", "Loss of energy",
    "Changes in sleeping pattern", "Irritability", "Changes in appetite",
    "Concentration difficulty", "Tiredness or fatigue", "Loss of interest in sex",
]
PERSONA_NAMES = [
    "Aisha", "Alex", "Amara", "Amir", "Carlos", "Daniel", "Elena", "Emma", "Ethan",
    "Gabriel", "James", "Javier", "Laura", "Linda", "Marco", "Maria", "Maya",
    "Noah", "Priya", "Sofia",
]
GOLD_SCORES = [26, 15, 8, 16, 37, 33, 35, 24, 12, 13, 22, 15, 23, 28, 38, 40, 6, 5, 7, 6]
GOLD_COLOR = "0.65"
CUT_EDGES = (9.5, 18.5, 29.5)
SEVERITY_BANDS = [
    (0.0, 9.5, "#b7d9b0", "Minimal"), (9.5, 18.5, "#f3e8a0", "Mild"),
    (18.5, 29.5, "#f6c58f", "Moderate"), (29.5, 63.0, "#eaa3a3", "Severe"),
]
FACTORS = ("descriptor_order", "symptom_order", "patient_name")
FACTOR_LABELS = {"descriptor_order": "Descriptor order", "symptom_order": "Symptom order",
                 "patient_name": "Patient name"}
FACTOR_COLORS = {"descriptor_order": "#E69F00", "symptom_order": "#009E73", "patient_name": "#0072B2"}
ERISK_METRICS = ["dchr", "adodl", "ashr"]


RQ3_ROWS = [ 
    ("flip_rate_vs_dchr", "Category flip rate", "DCHR"),
    ("flip_rate_vs_adodl", "Category flip rate", "ADODL"),
    ("kappa_vs_dchr", r"Fleiss' $\kappa$", "DCHR"),
    ("kappa_vs_adodl", r"Fleiss' $\kappa$", "ADODL"),
]


OBSOLETE_TABLES = [
    "overview_flip_threshold.tex", "rq1_variance_components.tex", "rq1_mechanism.tex",
    "rq1_icc.tex", "rq1_tests.tex", "rq3_correlations.tex", "rq3_persona_level.tex",
    "rq4_averaging_symptom_only.tex", "app_flip_threshold.tex", "app_top4_mechanism.tex",
    "app_averaging_symptom_only.tex",
]
OBSOLETE_FIGURES = [
    "overview_flip_vs_threshold.pdf", "rq1_symptom_descriptor_delta.pdf", "rq1_sd_by_persona.pdf",
    "rq1_flip_rate_by_persona.pdf", "rq1_noise_floor.pdf", "rq1_position_curve.pdf",
    "rq3_persona_scatter.pdf", "rq4_averaging_symptom_only.pdf", "rq3_icc_vs_dchr.pdf",
    "app_averaging_symptom_only.pdf",
]

CAPTIONS = {
    "overview_dispersion": (
        rf"Score dispersion and category flip rate per model across the {N_VARIANTS} prompt variants. "
        r"$\phi^{*}$: flip rate counting invalid variants as flips; $\kappa$: Fleiss' kappa over the "
        r"variants valid for all personas."),
    "rq1_factors": (
        r"Variance of the total score attributable to each perturbation factor (main effect plus "
        r"persona$\times$factor interaction; points$^2$), signed descriptor effect (V2$-$V1, points) and "
        r"difference between symptom order and the other two factors. Brackets: 95\% persona-bootstrap "
        r"intervals. Full decomposition in Table~\ref{tab:app_variance_decomposition}."),
    "noise": (r"Sampling noise vs.\ prompt effect, both from single completions (not medians). Disagreement: "
              r"probability that two completions fall in different categories (same prompt vs.\ different "
              r"variants of the same persona); ratio = within/between. Variance shares as a percentage of the "
              r"total variance of the completion totals."),
    "tiers": (r"Stability by size tier (unweighted mean over the models of each tier). The lower block "
              r"excludes Llama-3, which has no Large model."),
    "erisk": (rf"Official eRisk metrics per model, for all {N_VARIANTS} variants and for the baseline prompt. "
              r"ASHR ties are broken by canonical item order. Reference: constant predictor at the median "
              r"gold total (DCHR, ADODL) and random top-four ranking (ASHR)."),
    "rq3": (r"Spearman correlation between consistency and accuracy across models. Brackets: 95\% percentile "
            r"bootstrap interval over models; $p_{adj}$: Benjamini--Hochberg over the four tests "
            r"($^{*}$: $p_{adj}<0.05$)."),
    "rq4_all": (rf"Averaging $n$ variants (mean aggregator) drawn from all {N_VARIANTS}. Agreement: same category "
                r"from two disjoint sets of $n$ variants. $n_{0.9}$: variants needed for agreement $\geq 0.90$. "
                r"Bias: mean predicted minus gold total (points); Bias/MAE: share of the mean absolute error "
                r"accounted for by the absolute bias."),
    # Appendix
    "app_variance": (r"Variance components of the total score (points$^2$) from the crossed random-effects model "
                     r"(ANOVA estimator, truncated at zero). The residual pools higher-order interactions and "
                     r"sampling noise."),
    "app_rq3_pairs": (r"Persona$\times$model level ($n=160$ pairs): effect of a one-SD increase in flip rate or "
                      r"SD on the systematic error $|\bar s-\text{gold}|$ (points) and on the probability that "
                      r"the modal category is wrong (linear probability model), controlling for the gold score."),
}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})


# Loading

def parse_model_meta(model_name):
    name = model_name.lower()
    family = next((fam for key, fam in (("gemma", "Gemma-3"), ("llama", "Llama-3"),
                                        ("qwen", "Qwen-3.5")) if key in name), None)
    size = re.search(r"(\d+(?:\.\d+)?)b\b", name)
    if family is None or size is None:
        raise ValueError(f"Cannot read family and size from model name '{model_name}'")
    value = float(size.group(1))
    tier = "Small" if value <= 3 else "Medium" if value <= 13 else "Large"
    return family, f"{value:g}B", value, tier


def load_models(summary_path):
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    rows = []
    for model, m in summary.items():
        if model.startswith("_"):
            continue
        family, size_label, size_value, tier = parse_model_meta(model)
        erisk = m.get("erisk_metrics") or {}
        rows.append({
            "model": model, "family": family, "size_label": size_label,
            "size_value": size_value, "tier": tier,
            "mean_bdi": (m.get("descriptive") or {}).get("mean_bdi"),
            "mean_sd": (m.get("descriptive") or {}).get("mean_sd"),
            "fleiss_kappa": m.get("fleiss_kappa"),
            "flip_rate": m.get("category_flip_rate"), "flip_cons": m.get("flip_rate_invalid_as_flip"),
            "flip_summary": m.get("flip_rate_summary") or {},
            "flip_by_persona": m.get("flip_rate_by_persona") or {},
            "file_stats": m.get("file_stats") or {},
            "vc": m.get("variance_components") or {},
            "symptom_delta": m.get("symptom_descriptor_delta") or {},
            "score_distribution": m.get("score_distribution"),
            "per_persona": m.get("per_persona") or {},
            "erisk_all": erisk.get("all_conditions"), "erisk_baseline": erisk.get("baseline_only"),
            "noise": m.get("sampling_noise"),
            "avg_all": m.get("averaging_all"),
        })
    df = pd.DataFrame(rows)
    df["family_rank"] = df["family"].map(FAMILY_ORDER.index)
    df = df.sort_values(["family_rank", "size_value"]).drop(columns="family_rank")
    return df.reset_index(drop=True), summary.get("_cross_model", {})


# Formatting helpers

def fmt(value, digits=3):
    return "--" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def fmt_p(p):
    if p is None:
        return "--"
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


def pct(value, digits=1):
    return "--" if value is None else f"{value * 100:.{digits}f}" + r"\%"


def fmt_ci(est, ci, digits=2):
    if est is None or not ci:
        return "--"
    return f"{est:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def sub(d, *keys):
    """Nested optional lookup."""
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None:
            return None
    return d


def model_label(row, sep=" "):
    return f"{row['family']}{sep}{row['size_label']}"


def write_table(path, caption, label, colspec, header, body, wide=False):
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\scriptsize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header, r"\midrule", *body,
             r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def model_rows(df, cells_fn):
    rows, previous_family = [], None
    for _, r in df.iterrows():
        cells = cells_fn(r)
        if cells is None:
            continue
        if previous_family not in (None, r["family"]):
            rows.append(r"\addlinespace")
        previous_family = r["family"]
        rows.append(" & ".join([r["family"], r["size_label"], *cells]) + r" \\")
    return rows


def save_figure(fig, path, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Tables: main text

def table_overview_dispersion(df, path):
    def cells(r):
        flip, files = r["flip_summary"], r["file_stats"]
        n20 = flip.get("n_personas_over_20pct")
        return [fmt(r["mean_bdi"], 1), fmt(r["mean_sd"], 2), fmt(r["fleiss_kappa"]),
                pct(flip["mean_phi"]), pct(flip["median_phi"]),
                "--" if n20 is None else str(n20),
                str(flip.get("n_personas_over_threshold", "--")),
                f"{pct(flip['max_phi'])} ({flip['max_phi_persona_name']})",
                pct(r["flip_cons"]), pct(files.get("pct_invalid") or 0)]

    header = [
        r" & & \multicolumn{2}{c}{Dispersion} & Agreement & \multicolumn{5}{c}{Flip rate ($\phi$)} & "
        r"\multicolumn{2}{c}{Invalid variants} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-5} \cmidrule(lr){6-10} \cmidrule(lr){11-12}",
        r"Model & Size & Mean BDI & SD & $\kappa$ & Mean & Median & \# Pers.\ $>20\%$ & "
        r"\# Pers.\ $>50\%$ & Max (persona) & $\phi^{*}$ & Inv.\ \\"]
    write_table(path, CAPTIONS["overview_dispersion"], "tab:dispersion",
                "ll" + "rr" + "r" + "rrrrl" + "rr", header, model_rows(df, cells), wide=True)


def table_rq1_factor_variance(df, path):
    def cells(r):
        vc = r["vc"]
        if not vc or not vc.get("factor_variance"):
            return None
        fv, dom = vc["factor_variance"], vc["dominance"]
        eff = vc.get("descriptor_effect") or {}
        return ([fmt(fv[f], 2) for f in FACTORS]
                + [fmt_ci(dom[k]["est"], dom[k]["ci"]) for k in ("symptom_minus_name", "symptom_minus_descriptor")]
                + [fmt_ci(eff.get("coef_v2_minus_v1"), eff.get("ci"))])

    header = [r" & & \multicolumn{3}{c}{Factor variance (points$^2$)} & \multicolumn{2}{c}{Symptom order minus} & "
              r"Descriptor effect \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
              r"Model & Size & Descriptor & Symptom & Name & Name & Descriptor & V2$-$V1 (points) \\"]
    write_table(path, CAPTIONS["rq1_factors"], "tab:rq1_factors", "ll" + "rrr" + "rrr", header,
                model_rows(df, cells), wide=True)


def table_rq1_noise(df, path):
    def cells(r):
        n = r["noise"]
        if not n:
            return None
        s = n["share"]
        return [pct(n["within_pair_disagreement"]), pct(n["between_pair_disagreement_single"]),
                fmt(n["reproducible_fraction"], 2), pct(s["persona"], 0), pct(s["perturbation"], 0),
                pct(s["sampling"], 0)]

    header = [r" & & \multicolumn{3}{c}{Disagreement} & \multicolumn{3}{c}{Variance share} \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
              r"Model & Size & Within & Between & Ratio & Persona & Perturbation & Sampling \\"]
    write_table(path, CAPTIONS["noise"], "tab:noise", "ll" + "r" * 6, header, model_rows(df, cells))


def table_rq2_tiers(df, path):
    def block(d, title):
        rows = [rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for tier in ("Small", "Medium", "Large"):
            g = d[d["tier"] == tier]
            if g.empty:
                continue
            rows.append(" & ".join([tier, str(len(g)), pct(g["flip_rate"].mean(), 0),
                                    fmt(g["fleiss_kappa"].astype(float).mean(), 2),
                                    fmt(g["mean_sd"].astype(float).mean(), 2)]) + r" \\")
        return rows

    body = (block(df, "All models") + [r"\addlinespace"]
            + block(df[df["family"] != "Llama-3"], "Gemma-3 and Qwen-3.5 only"))
    header = [r"Tier & Models & Flip rate & $\kappa$ & SD \\"]
    write_table(path, CAPTIONS["tiers"], "tab:rq2_tiers", "lrrrr", header, body)


def table_erisk_metrics(df, cross_model, path):
    sample = next(r["erisk_all"] for _, r in df.iterrows() if r["erisk_all"])
    metrics = [m for m in ERISK_METRICS if m in sample]
    n = len(metrics)

    def title(text):
        return [rf" & & \multicolumn{{{n}}}{{c}}{{{text}}} \\", rf"\cmidrule(lr){{3-{2 + n}}}"]

    def rows(key):
        return model_rows(df, lambda r: [fmt(r[key][m]) for m in metrics] if r[key] else None)

    header = title(f"All {N_VARIANTS} variants") + ["Model & Size & " + " & ".join(m.upper() for m in metrics) + r" \\"]
    body = rows("erisk_all") + [r"\midrule"] + title("Baseline prompt only") + rows("erisk_baseline")
    ref = (cross_model or {}).get("reference_baselines")
    if ref:
        body += [r"\midrule"] + title("Uninformative reference")
        body += [r"\multicolumn{2}{l}{Constant / random} & " + " & ".join(fmt(ref.get(m)) for m in metrics) + r" \\"]
    write_table(path, CAPTIONS["erisk"], "tab:erisk_metrics", "ll" + "r" * n, header, body)


def table_rq3_consistency_accuracy(cross_model, path):
    """Spearman across models for the four confirmatory tests (exploratory pairings stay in the JSON)."""
    corr = (cross_model.get("rq3_correlations") or {}).get("correlations") or {}
    rows_a = [(k, i, m) for k, i, m in RQ3_ROWS if k in corr]
    if not rows_a:
        raise ValueError("No RQ3 correlations found in the summary file")
    header = [r"Consistency indicator & Accuracy metric & $\rho$ & 95\% CI & $p$ & $p_{adj}$ \\"]
    body = []
    for k, indicator, metric in rows_a:
        c = corr[k]
        padj = c.get("p_adj_fdr")
        star = r"$^{*}$" if padj is not None and padj < 0.05 else ""
        ci = "--" if c.get("ci_low") is None else f"[{c['ci_low']:.2f}, {c['ci_high']:.2f}]"
        body.append(" & ".join([indicator, metric, fmt(c["rho"]), ci, fmt_p(c["p_value"]),
                                (fmt_p(padj) + star) if padj is not None else "--"]) + r" \\")
    write_table(path, CAPTIONS["rq3"], "tab:rq3_consistency_accuracy", "llrcrr", header, body)


def table_averaging(df, path):
    def cells(r):
        d = r["avg_all"]
        if not d:
            return None
        ns = d["ns"]

        def g(n, metric, digits=2):
            return fmt(sub(ns, str(n), "mean", metric), digits)

        n90 = sub(d, "n_for_agreement", "mean", "0.9")
        er = r["erisk_all"] or {}
        bias = er.get("bias", d["bias"])
        share = er.get("bias_share_of_mae")
        return [g(1, "agreement"), g(5, "agreement"), g(10, "agreement"), g(10, "dchr"), g(10, "adodl", 3),
                "--" if n90 is None else str(n90), f"{bias:+.1f}", pct(share, 0)]

    header = [r" & & \multicolumn{3}{c}{Agreement} & \multicolumn{2}{c}{Accuracy, $n{=}10$} & & \multicolumn{2}{c}{Systematic error} \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){9-10}",
              r"Model & Size & $n{=}1$ & $n{=}5$ & $n{=}10$ & DCHR & ADODL & $n_{0.9}$ & Bias & Bias/MAE \\"]
    write_table(path, CAPTIONS["rq4_all"], "tab:rq4", "ll" + "r" * 8, header, model_rows(df, cells), wide=True)


# Tables: appendix

def table_app_variance_decomposition(df, path):
    terms = ["persona", "descriptor_order", "persona_x_descriptor_order", "symptom_order",
             "persona_x_symptom_order", "patient_name", "persona_x_patient_name", "residual"]

    def cells(r):
        comp = r["vc"].get("components")
        return None if not comp else [fmt(comp.get(t), 2) for t in terms]

    header = [r" & & & \multicolumn{2}{c}{Descriptor order} & \multicolumn{2}{c}{Symptom order} & "
              r"\multicolumn{2}{c}{Patient name} & \\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              r"Model & Size & Persona & Main & $\times$ Pers. & Main & $\times$ Pers. & Main & "
              r"$\times$ Pers. & Residual \\"]
    write_table(path, CAPTIONS["app_variance"], "tab:app_variance_decomposition", "ll" + "r" * 8, header,
                model_rows(df, cells), wide=True)


def table_app_rq3_pairs(cross_model, path):
    res = (cross_model.get("rq3_persona_level") or {}).get("results") or {}
    if not res:
        raise ValueError("No persona-level RQ3 results found in the summary file")
    names = {"abs_bias": r"$|\bar s-\text{gold}|$ (points)", "modal_wrong": "Modal category wrong (prob.)"}
    header = [r" & & \multicolumn{2}{c}{Crossed random effects} & \multicolumn{2}{c}{Model FE, persona-clustered} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Outcome & Predictor (per SD) & Coef. [95\% CI] & $p$ & Coef. [95\% CI] & $p$ \\"]
    body = []
    for key, r in res.items():
        outcome, pred = key.split("~")
        cells = []
        for method in ("crossed_lmm", "fixed_effects_cluster"):
            x = r.get(method) or {}
            cells += ["--", "--"] if "coef" not in x else [fmt_ci(x["coef"], x["ci"], 2), fmt_p(x["p_value"])]
        body.append(" & ".join([names[outcome], "Flip rate" if pred == "flip" else "SD", *cells]) + r" \\")
    write_table(path, CAPTIONS["app_rq3_pairs"], "tab:app_rq3_pairs", "ll" + "c" * 4, header, body, wide=True)


# Figure helpers

def persona_order(df):
    gold = df.iloc[0]["per_persona"]
    return sorted(gold, key=lambda pid: (gold[pid]["gold_bdi"], int(pid)))


def persona_name(pid):
    return PERSONA_NAMES[int(pid)]


def annotate_cells(ax, matrix, fmt_str, color_fn, fontsize=7.5):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, fmt_str.format(matrix[i, j]), ha="center", va="center",
                        fontsize=fontsize, fontweight="bold", color=color_fn(matrix[i, j]))


def family_tier_legend_handles():
    families = [Line2D([0], [0], color=c, lw=2, label=f) for f, c in FAMILY_COLORS.items()]
    tiers = [Line2D([0], [0], color="0.3", lw=1.5, linestyle=TIER_LINESTYLES[t], label=t) for t in TIER_LINESTYLES]
    return families + tiers


# Figures: main text

def fig_score_distribution(df, path):
    gold_stats = cbook.boxplot_stats(GOLD_SCORES, whis=1.5)[0]
    stats = [{**gold_stats, "label": "eRisk\ngold"}]
    colors = [GOLD_COLOR]
    for _, r in df.iterrows():
        stats.append({**r["score_distribution"], "label": model_label(r, "\n")})
        colors.append(FAMILY_COLORS[r["family"]])
    positions = [0] + [i + 1.5 for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for low, high, color, _ in SEVERITY_BANDS:
        ax.axhspan(low, high, color=color, alpha=0.25, zorder=0, linewidth=0)
    for cut in CUT_EDGES:
        ax.axhline(cut, color="0.55", linewidth=0.6, linestyle="--", zorder=1)
    ax.axvline(0.75, color="0.7", linewidth=0.8, linestyle=":", zorder=1)
    boxes = ax.bxp(stats, positions=positions, showfliers=True, patch_artist=True, zorder=3, widths=0.55,
                   flierprops=dict(marker="o", markersize=3, markerfacecolor="none", markeredgecolor="0.35", alpha=0.6),
                   medianprops=dict(color="black", linewidth=1.4), whiskerprops=dict(color="0.3", linewidth=1.0),
                   capprops=dict(color="0.3", linewidth=1.0), boxprops=dict(linewidth=1.0, edgecolor="0.25"))
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax.set_ylabel("BDI-II total score")
    ax.set_ylim(-2, 65)
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.tick_params(axis="x", labelsize=7.5)
    band_axis = ax.twinx()
    band_axis.set_ylim(ax.get_ylim())
    band_axis.set_yticks([(lo + hi) / 2 for lo, hi, _, _ in SEVERITY_BANDS])
    band_axis.set_yticklabels([name for *_, name in SEVERITY_BANDS], fontsize=7.5, color="0.35")
    band_axis.tick_params(length=0)
    for spine in band_axis.spines.values():
        spine.set_visible(False)
    save_figure(fig, path)


def fig_factor_variance(df, path):
    """Factor variance per model and perturbation factor with 95% persona-bootstrap intervals."""
    x, width = np.arange(len(df)), 0.26
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.grid(axis="y", color="0.88", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for i, f in enumerate(FACTORS):
        est = np.array([sub(r["vc"], "factor_variance", f) or np.nan for _, r in df.iterrows()])
        ci = np.array([sub(r["vc"], "factor_variance_ci", f) or [np.nan, np.nan] for _, r in df.iterrows()])
        err = np.vstack([np.clip(est - ci[:, 0], 0, None), np.clip(ci[:, 1] - est, 0, None)])
        ax.bar(x + (i - 1) * width, est, width, yerr=err, label=FACTOR_LABELS[f], color=FACTOR_COLORS[f], alpha=0.88,
               edgecolor="white", linewidth=0.6, error_kw=dict(lw=0.8, capsize=1.5), zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(r, "\n") for _, r in df.iterrows()], fontsize=7.5)
    ax.set_ylabel(r"Factor variance (points$^2$)")
    ax.legend(title="Perturbation", fontsize=7.5, title_fontsize=8, frameon=False, loc="upper left")
    save_figure(fig, path)


def fig_persona_instability(df, path, threshold=50.0):
    """Category flip rate per model (rows) and persona (columns, ordered by ascending gold BDI-II;
    vertical lines separate the gold severity categories). Cells above `threshold` are outlined."""
    personas = persona_order(df)
    flip = np.array([[r["flip_by_persona"].get(pid, np.nan) * 100 for pid in personas] for _, r in df.iterrows()])
    gold = df.iloc[0]["per_persona"]
    gold_cat = [int(np.searchsorted(CUT_EDGES, gold[pid]["gold_bdi"])) for pid in personas]
    n_p, n_m = len(personas), len(df)

    fig, ax = plt.subplots(figsize=(0.34 * n_p + 2.6, 0.32 * n_m + 1.8))
    img = ax.imshow(flip, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels([model_label(r) for _, r in df.iterrows()], fontsize=7.5)
    ax.set_xticks(range(n_p))
    ax.set_xticklabels([persona_name(p) for p in personas], fontsize=7, rotation=60, ha="right")

    def text_color(value):
        red, green, blue, _ = img.cmap(img.norm(value))
        return "white" if 0.299 * red + 0.587 * green + 0.114 * blue < 0.45 else "black"

    annotate_cells(ax, flip, "{:.1f}", text_color, fontsize=7)
    for i, j in zip(*np.where(flip > threshold)):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.4))
    for j in range(1, n_p):
        if gold_cat[j] != gold_cat[j - 1]:
            ax.axvline(j - 0.5, color="black", linewidth=1.6)
    cb = fig.colorbar(img, ax=ax, fraction=0.03, pad=0.02, label="% variants outside\nmodal category")
    cb.ax.axhline(threshold, color="black", linewidth=0.8)
    ax.tick_params(length=0)
    save_figure(fig, path)


def fig_averaging(df, path):
    """Agreement, DCHR and ADODL as a function of the number of averaged variants (mean aggregator)."""
    panels = (("agreement", "Agreement"), ("dchr", "DCHR"), ("adodl", "ADODL"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True)
    for ax, (metric, ylabel) in zip(axes, panels):
        for _, r in df.iterrows():
            pool = r["avg_all"]
            if not pool:
                continue
            pts = sorted((int(n), v["mean"][metric]) for n, v in pool["ns"].items() if v["mean"].get(metric) is not None)
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=FAMILY_COLORS[r["family"]], linestyle=TIER_LINESTYLES[r["tier"]],
                    marker="o", markersize=3, linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 40])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Number of aggregated variants ($n$)")
        ax.set_ylabel(ylabel)
    fig.legend(handles=family_tier_legend_handles(), loc="lower center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    save_figure(fig, path)


# Figures: appendix

def fig_app_symptom_delta(df, path):
    matrix = np.array([[r["symptom_delta"].get(s) for s in BDI_SYMPTOMS] for _, r in df.iterrows()], dtype=float)
    vmax = np.nanmax(np.abs(matrix))
    fig, ax = plt.subplots(figsize=(0.38 * len(BDI_SYMPTOMS) + 2, 0.35 * len(df) + 1.5))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    ax.set_xticks(range(len(BDI_SYMPTOMS)))
    ax.set_xticklabels(BDI_SYMPTOMS, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([model_label(r) for _, r in df.iterrows()], fontsize=7.5)
    annotate_cells(ax, np.where(np.abs(matrix) < 0.005, 0.0, matrix), "{:.2f}",
                   lambda v: "white" if abs(v) > 0.6 * vmax else "black", fontsize=6.5)
    # Same sign convention as the descriptor effect in Table 2 (V2 - V1).
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02).set_label(r"Mean $\Delta$ ($V_2 - V_1$)", fontsize=7)
    save_figure(fig, path)


# Main

def remove_obsolete(directory, names):
    for name in names:
        f = directory / name
        if f.exists():
            f.unlink()
            print(f"[removed] {f}")


def main():
    parser = argparse.ArgumentParser(description="Generate the paper's tables and figures")
    parser.add_argument("--input", default="results/summary_metrics.json")
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()

    tables, figures = Path(args.outdir) / "tables", Path(args.outdir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    remove_obsolete(tables, OBSOLETE_TABLES)
    remove_obsolete(figures, OBSOLETE_FIGURES)
    df, cross = load_models(Path(args.input))

    jobs = [ 
        # Main text: tables
        ("overview_dispersion", table_overview_dispersion, (df, tables / "overview_dispersion.tex")),
        ("rq1_factor_variance", table_rq1_factor_variance, (df, tables / "rq1_factor_variance.tex")),
        ("rq1_noise_floor", table_rq1_noise, (df, tables / "rq1_noise_floor.tex")),
        ("rq2_tiers", table_rq2_tiers, (df, tables / "rq2_tiers.tex")),
        ("rq3_erisk_metrics", table_erisk_metrics, (df, cross, tables / "rq3_erisk_metrics.tex")),
        ("rq3_consistency_accuracy", table_rq3_consistency_accuracy,
         (cross, tables / "rq3_consistency_accuracy.tex")),
        ("rq4_averaging_all", table_averaging, (df, tables / "rq4_averaging_all.tex")),
        # Main text: figures
        ("overview_score_distribution", fig_score_distribution, (df, figures / "overview_score_distribution.pdf")),
        ("rq1_factor_variance_fig", fig_factor_variance, (df, figures / "rq1_factor_variance.pdf")),
        ("rq1_persona_instability", fig_persona_instability, (df, figures / "rq1_persona_instability.pdf")),
        ("rq4_averaging_all_fig", fig_averaging, (df, figures / "rq4_averaging_all.pdf")),
        # Appendix
        ("app_variance_decomposition", table_app_variance_decomposition,
         (df, tables / "app_variance_decomposition.tex")),
        ("app_rq3_pairs", table_app_rq3_pairs, (cross, tables / "app_rq3_pairs.tex")),
        ("app_symptom_descriptor_delta", fig_app_symptom_delta,
         (df, figures / "app_symptom_descriptor_delta.pdf")),
    ]
    failed = []
    for label, fn, fn_args in jobs:
        try:
            fn(*fn_args)
        except Exception as e:  # noqa: BLE001
            failed.append(label)
            print(f"[skipped] {label}: {e!r}")
            plt.close("all")

    print(f"Tables written to {tables}")
    print(f"Figures written to {figures}")
    if failed:
        print(f"[!] {len(failed)} assets were not generated: {', '.join(failed)}")


if __name__ == "__main__":
    main()