import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.cbook as cbook
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter

# Constants

N_VARIANTS = 200
FAMILY_ORDER = ["Gemma-3", "Llama-3", "Qwen-3.5"]
FAMILY_COLORS = {"Gemma-3": "#2f6fd6", "Llama-3": "#d1495b", "Qwen-3.5": "#12a38a"}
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
    (0.0, 9.5, "0.97", "Minimal"), (9.5, 18.5, "0.91", "Mild"),
    (18.5, 29.5, "0.97", "Moderate"), (29.5, 63.0, "0.91", "Severe"),
]
FACTORS = ("descriptor_order", "symptom_order", "patient_name")
FACTOR_LABELS = {"descriptor_order": "Descriptor order", "symptom_order": "Symptom order",
                 "patient_name": "Patient name"}
# Purple and grey, so that factor colours are not confused with the family colours
PERTURBATION_ORANGE = "#f26b1d"
FACTOR_COLORS = {"descriptor_order": "#fdb874", "symptom_order": PERTURBATION_ORANGE, "patient_name": "0.72"}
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
    # Figures are saved as PNG; remove old PDF versions.
    "overview_score_distribution.pdf",
    "rq1_factor_variance.pdf",
    "rq1_persona_instability.pdf",
    "rq4_averaging_all.pdf",
    "rq1_flip_distance.pdf",
    "app_symptom_descriptor_delta.pdf",
]

CAPTIONS = {
    "overview_dispersion": (
        rf"Score dispersion, agreement and category flip rate per model across the {N_VARIANTS} prompt variants. "
        r"SD is the standard deviation of the total score within each persona (BDI-II points, mean over "
        r"personas). $\kappa$ is Fleiss' kappa over the four categories and ICC is ICC(A,1) of the total score, "
        r"both over the variants valid for all personas. Brackets: 95\% persona-bootstrap percentile intervals "
        r"(1{,}000 resamples of the 20 personas). MAD, the flip rate counting invalid variants as flips and the "
        r"share of invalid variants are in Table~\ref{tab:app_dispersion_extra}."),
    "dispersion_extra": (
        r"Additional dispersion metrics of Table~\ref{tab:dispersion}. MAD is the median absolute deviation of "
        r"the total score within each persona (BDI-II points, mean over personas). $\phi^{*}$ is the flip rate "
        r"counting invalid variants as flips, and Inv.\ the share of invalid variants."),
    "rq1_factors": (
        r"Variance of the total score attributable to each perturbation factor (main effect plus "
        r"persona$\times$factor interaction; points$^2$), signed descriptor effect (V2$-$V1, points) and "
        r"difference between symptom order and the other two factors. Brackets: 95\% persona-bootstrap "
        r"intervals. Full decomposition in Table~\ref{tab:app_variance_decomposition}."),
    "noise": (r"Sampling noise vs.\ prompt effect. Disagreement is the probability that two scores fall in "
              r"different categories (same prompt vs.\ different variants of the same persona). The first block "
              r"uses single completions and ratio = within/between. \textit{Median} gives the between-variant "
              r"disagreement of the median scores used in Table~\ref{tab:dispersion}, on the same prompts. Variance "
              r"shares are a percentage of the total variance of the completion totals. \textit{Serving stack} gives the "
              r"category disagreement between two greedy runs of the same prompt (the larger of batch size 1 vs.\ batch "
              r"size 1 and batch size 1 vs.\ batched, on 20 variants $\times$ 20 personas). \textit{Adj.\ ratio} subtracts it "
               r"from the within-prompt disagreement before dividing by the between disagreement. It is a heuristic "
               r"point estimate, not a bound, because the control ran under greedy decoding on 20 of the variants. "
               r"Brackets give 95\% persona-bootstrap percentile intervals."),
    "decoding": (r"Decoding control. All 200 variants were rescored under greedy decoding (one completion per "
                 r"prompt) and at temperatures 0.2 and 0.5 (three completions, seed 0); 0.7 is the main run. Flip rate "
                 r"as in Table~\ref{tab:dispersion}, on the median of the completions (the single completion under "
                 r"greedy decoding). Ratio is the within/between disagreement of Table~\ref{tab:noise}; it is not "
                 r"defined under greedy decoding, which gives one completion per prompt. Symptom order is the variance "
                 r"attributable to symptom order (points$^2$, as in Table~\ref{tab:rq1_factors})."),
    "zero_rule": (r"Ablation of the rule that assigns 0 to ambiguous or insufficient evidence. All 200 variants were "
                  r"rescored without that sentence (T $=0.7$, three completions, seed 0), with the rest of the prompt "
                  r"unchanged. Bias as in Table~\ref{tab:erisk_metrics}; change is the paired mean over personas "
                  r"(no rule $-$ rule) with its 95\% persona-bootstrap interval. Items at 0 of the 21 and flip rate as "
                  r"in Tables~\ref{tab:app_zero_coverage} and~\ref{tab:dispersion}."),
    "fixed_prompt": (r"Averaging randomized prompts vs.\ repeated sampling of the baseline prompt at equal budget "
                     r"(mean aggregator). \textit{Prompts}: $n$ variants of Table~\ref{tab:rq4}. \textit{Fixed}: $n$ sets "
                     r"of three completions of the baseline prompt (120 completions per persona, 40 sets), each scored like "
                     r"a variant. $n_{0.9}$ as in Table~\ref{tab:rq4} (-- if not reached with up to 40 variants or 20 sets). "
                     r"Bias as in Table~\ref{tab:rq4}, over all variants or sets. Same category: share of personas "
                     r"whose fixed-prompt mean (40 sets) falls in the category of the mean over the 200 variants."),
    "new_variants": (r"Agreement of the averaged category on 40 new variants (10 new symptom orders, two names not "
                     r"used as a name level, two descriptor orders; T $=0.7$, three completions), mean aggregator. "
                     r"\textit{Main}: two disjoint sets of $n$ of the 200 variants, as in Table~\ref{tab:rq4}. "
                     r"\textit{New}: two disjoint sets of $n$ new variants. \textit{Across}: $n$ new variants against "
                     r"$n$ of the 200. Same category: share of personas whose mean over the new variants falls in the "
                     r"category of the mean over the 200 variants."),
    "external": (r"Second set of transcripts. The same 200 variants (T $=0.7$, three completions) scored on the "
                 r"conversations of our second eRisk 2026 system with the same 20 personas (Run 2), next to the main "
                 r"corpus (Run 1). Flip rate as in Table~\ref{tab:dispersion}; variance attributable to each factor "
                 r"(points$^2$) as in Table~\ref{tab:rq1_factors}; ratio as in Table~\ref{tab:noise}; bias as in "
                 r"Table~\ref{tab:erisk_metrics}. Invalid variants are imputed as in Table~\ref{tab:rq1_factors} "
                 r"(4.4\% in Llama-3 1B, 1.4\% in Gemma-3 1B, at most 0.6\% in the other models). Brackets give 95\% "
                  r"persona-bootstrap percentile intervals; \textit{R2/R1} is the symptom-order variance of Run 2 divided "
                  r"by that of Run 1, with the same personas resampled in both runs."),
    "zero_coverage": (r"Items scored 0, averaged over all 200 variants. Bias: mean predicted minus gold total "
                      r"(points). Items at 0: of the 21. Key symptoms at 0: share of the four gold key symptoms "
                      r"scored 0. Gold total unreachable: share of variants whose items not scored 0 could not "
                      r"reach the gold total even at the maximum score of 3."),
    "valid_strata": (r"Stability by number of valid completions per variant. Variants with no valid completion (0) "
                     r"are excluded from all statistics. The off-mode rate of a stratum is the share of its variants "
                     r"whose category differs from the modal category of the persona over all its valid variants "
                     r"(shown for strata with at least 50 variants). \textit{Three valid} recomputes the flip rate "
                     r"on the variants with three valid completions only, and \textit{One completion} with one "
                     r"randomly chosen valid completion per variant (mean of 20 draws)."),
    "tiers": (r"Stability by size tier (unweighted mean over the models of each tier). The lower block "
              r"excludes Llama-3, which has no Large model."),
    "erisk": (rf"Official eRisk metrics per model, for all {N_VARIANTS} variants and for the baseline prompt. "
              r"ASHR ties are broken by canonical item order. Reference: constant predictor at the median "
              r"gold total (DCHR, ADODL) and random top-four ranking (ASHR)."),
    "rq3": (r"Spearman correlation between consistency and accuracy across models. Brackets: 95\% percentile "
            r"bootstrap interval over models; $p_{adj}$: Benjamini--Hochberg over the four tests "
            r"($^{*}$: $p_{adj}<0.05$)."),
    "rq4_all": (rf"Averaging $n$ variants (mean aggregator) drawn from all {N_VARIANTS}. Agreement: same category "
                r"from two disjoint sets of $n$ variants. ASHR uses the top four of the item scores averaged over the same "
                r"$n$ variants. $n_{0.9}$: variants needed for agreement $\geq 0.90$. "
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

# Common figure style. Figures are drawn at their printed width (text width of the cas-sc class,
# 164.6 mm), so the font sizes below are the sizes on the page.
TEXT_WIDTH = 6.48
FS_SMALL = 6.5
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.2,
                     "figure.dpi": 150, "font.family": "sans-serif",
                     "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                     "mathtext.bf": "sans:bold", "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
                     "pdf.fonttype": 42})
# Palette. Model families: blue, raspberry, teal. Prompt perturbations and the instability they cause:
# orange (factor bars, flip-rate heatmap); grey is neutral (gold, patient name, severity bands).
CMAP_FLIP = LinearSegmentedColormap.from_list("flip", ["#ffffff", "#fee6cc", "#fdb874", "#f26b1d", "#a63603"])
CMAP_DELTA = LinearSegmentedColormap.from_list("delta", ["#1d4f9c", "#8fb8ea", "#ffffff", "#fdb874", "#a63603"])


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
            "mean_mad": (m.get("score_reliability") or {}).get("mean_mad"),
            "icc_a1": (m.get("score_reliability") or {}).get("icc_a1"),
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
            "valid_strata": m.get("valid_count_strata"),
            "stab_ci": m.get("stability_ci"),
            "zero_cov": m.get("zero_coverage"),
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
    fig.savefig(path, bbox_inches="tight", dpi=600)  # PNG for the journal, 600 dpi for text and lines
    plt.close(fig)


def cell_grid(ax, n_rows, n_cols, color="white", lw=0.6):
    """Thin separators between heatmap cells."""
    for i in range(1, n_rows):
        ax.axhline(i - 0.5, color=color, linewidth=lw)
    for j in range(1, n_cols):
        ax.axvline(j - 0.5, color=color, linewidth=lw)
    for spine in ax.spines.values():
        spine.set_visible(False)


# Tables: main text

def table_overview_dispersion(df, path):
    def cells(r):
        flip, c = r["flip_summary"], r["stab_ci"] or {}
        n20 = flip.get("n_personas_over_20pct")
        fl = c.get("mean_flip_ci")
        flip_ci = "--" if not fl else f"{flip['mean_phi'] * 100:.1f} [{fl[0] * 100:.1f}, {fl[1] * 100:.1f}]"
        return [fmt(r["mean_bdi"], 1), fmt(r["mean_sd"], 2),
                fmt_ci(r["fleiss_kappa"], c.get("fleiss_kappa_ci"), 3), fmt_ci(r["icc_a1"], c.get("icc_a1_ci"), 3),
                flip_ci, f"{flip['median_phi'] * 100:.1f}",
                "--" if n20 is None else str(n20),
                f"{flip['max_phi'] * 100:.1f} ({flip['max_phi_persona_name']})"]

    header = [
        r" & & \multicolumn{2}{c}{Score} & \multicolumn{2}{c}{Agreement} & \multicolumn{4}{c}{Flip rate $\phi$ (\%)} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-10}",
        r"Model & Size & Mean BDI & SD & $\kappa$ & ICC & Mean & Median & \# Pers.\ $>20\%$ & Max (persona) \\"]
    write_table(path, CAPTIONS["overview_dispersion"], "tab:dispersion",
                "ll" + "rr" + "rr" + "rrrl", header, model_rows(df, cells), wide=True)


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


def serving_disagreement(serving, model):
    """Larger category disagreement of the two serving-stack comparisons, or None."""
    r = (serving or {}).get(model)
    if not r:
        return None
    return max(r["rep1_vs_rep2"]["category_disagreement"], r["batch1_vs_batched"]["category_disagreement"])


def table_rq1_noise(df, path, serving=None, checks=None):
    def cells(r):
        n = r["noise"]
        if not n:
            return None
        s = n["share"]
        row = [pct(n["within_pair_disagreement"]), pct(n["between_pair_disagreement_single"]),
               fmt(n["reproducible_fraction"], 2), pct(n.get("between_pair_disagreement_median")), pct(s["persona"], 0), pct(s["perturbation"], 0),
               pct(s["sampling"], 0)]
        if serving:
            adj = sub(checks, "adjusted_ratio", r["model"], "adjusted_ratio") or {}
            row += [pct(serving_disagreement(serving, r["model"])), fmt_ci(adj.get("est"), adj.get("ci"))]
        return row

    if serving:
        header = [r" & & \multicolumn{3}{c}{Disagreement, single completions} & Median & \multicolumn{3}{c}{Variance share} & \multicolumn{2}{c}{Serving stack} \\",
                  r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
                  r"Model & Size & Within & Between & Ratio & Between & Persona & Perturbation & Sampling & Disagr. & Adj.\ ratio \\"]
        write_table(path, CAPTIONS["noise"], "tab:noise", "ll" + "r" * 9, header, model_rows(df, cells))
        return
    header = [r" & & \multicolumn{3}{c}{Disagreement, single completions} & Median & \multicolumn{3}{c}{Variance share} \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}",
              r"Model & Size & Within & Between & Ratio & Between & Persona & Perturbation & Sampling \\"]
    write_table(path, CAPTIONS["noise"], "tab:noise", "ll" + "r" * 7, header, model_rows(df, cells))


def table_decoding(df, decoding, path):
    """Decoding control: flip rate, within/between ratio and symptom-order variance
    under greedy decoding and temperatures 0.2, 0.5 and 0.7 (main run)."""
    runs = {k: {r["model"]: r for _, r in d.iterrows()} for k, d in decoding.items()}
    runs["0.7"] = {r["model"]: r for _, r in df.iterrows()}

    def cells(r):
        m = r["model"]
        flips = [pct(runs[k][m]["flip_rate"]).replace(r"\%", "") for k in ("greedy", "0.2", "0.5", "0.7")]
        ratios = [fmt(sub(runs[k][m]["noise"], "reproducible_fraction"), 2) for k in ("0.2", "0.5", "0.7")]
        so = [fmt(sub(runs[k][m]["vc"], "factor_variance", "symptom_order"), 2) for k in ("greedy", "0.7")]
        return flips + ratios + so

    header = [r" & & \multicolumn{4}{c}{Flip rate (\%)} & \multicolumn{3}{c}{Ratio} & \multicolumn{2}{c}{Symptom order} \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
              r"Model & Size & Greedy & 0.2 & 0.5 & 0.7 & 0.2 & 0.5 & 0.7 & Greedy & 0.7 \\"]
    write_table(path, CAPTIONS["decoding"], "tab:decoding", "ll" + "r" * 9, header, model_rows(df, cells))


def table_zero_rule(df, ablation, changes, path):
    """Ablation of the "ambiguous -> 0" rule."""
    ab = {r["model"]: r for _, r in ablation.iterrows()}

    def cells(r):
        m, b = r["model"], ab.get(r["model"])
        if b is None or m not in changes:
            return None
        c = changes[m]["bias_change"]
        return [fmt(sub(r["erisk_all"], "bias"), 1), fmt(sub(b["erisk_all"], "bias"), 1),
                f"{c['mean']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]",
                fmt(sub(r["zero_cov"], "zero_items"), 1), fmt(sub(b["zero_cov"], "zero_items"), 1),
                pct(r["flip_rate"]).replace(r"\%", ""), pct(b["flip_rate"]).replace(r"\%", ""),
                fmt(sub(r["erisk_all"], "dchr")), fmt(sub(b["erisk_all"], "dchr"))]

    header = [r" & & \multicolumn{3}{c}{Bias (points)} & \multicolumn{2}{c}{Items at 0} & \multicolumn{2}{c}{Flip rate (\%)} & \multicolumn{2}{c}{DCHR} \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
              r"Model & Size & Rule & No rule & Change & Rule & No rule & Rule & No rule & Rule & No rule \\"]
    write_table(path, CAPTIONS["zero_rule"], "tab:zero_rule", "ll" + "r" * 9, header, model_rows(df, cells))


def table_fixed_prompt(df, fixed, path):
    """Fixed-prompt baseline at equal budget."""
    def cells(r):
        m = r["model"]
        if m not in fixed or not r["avg_all"]:
            return None
        P, F = r["avg_all"], fixed[m]["averaging_fixed"]
        g = lambda a, k: sub(a, "ns", "10", "mean", k)  # noqa: E731
        n09 = lambda a: str(sub(a, "n_for_agreement", "mean", "0.9") or "--")  # noqa: E731
        return [n09(P), n09(F), fmt(g(P, "agreement"), 2), fmt(g(F, "agreement"), 2),
                fmt(g(P, "dchr")), fmt(g(F, "dchr")), f"{sub(r['erisk_all'], 'bias'):+.1f}", f"{fixed[m]['fixed_bias']:+.1f}",
                pct(fixed[m]["fixed_mean_same_category_as_variant_mean"], 0).replace(r"\%", "")]

    header = [r" & & \multicolumn{2}{c}{$n_{0.9}$} & \multicolumn{2}{c}{Agreement, $n{=}10$} & \multicolumn{2}{c}{DCHR, $n{=}10$} & \multicolumn{2}{c}{Bias} & Same \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
              r"Model & Size & Prompts & Fixed & Prompts & Fixed & Prompts & Fixed & Prompts & Fixed & category (\%) \\"]
    write_table(path, CAPTIONS["fixed_prompt"], "tab:fixed_prompt", "ll" + "r" * 9, header, model_rows(df, cells))


def table_new_variants(df, new, path):
    """Agreement over new perturbations at n = 5 and n = 10."""
    def cells(r):
        m = r["model"]
        if m not in new or not r["avg_all"]:
            return None
        P, N, X = r["avg_all"], new[m]["averaging_new"], new[m]["cross_pool_agreement"]
        g = lambda a, n: fmt(sub(a, "ns", n, "mean", "agreement"), 2)  # noqa: E731
        return ([v for n in ("5", "10") for v in (g(P, n), g(N, n), fmt(X.get(n), 2))]
                + [pct(new[m]["new_mean_same_category_as_main_mean"], 0).replace(r"\%", "")])

    header = [r" & & \multicolumn{3}{c}{Agreement, $n{=}5$} & \multicolumn{3}{c}{Agreement, $n{=}10$} & Same \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
              r"Model & Size & Main & New & Across & Main & New & Across & category (\%) \\"]
    write_table(path, CAPTIONS["new_variants"], "tab:new_variants", "ll" + "r" * 7, header, model_rows(df, cells))


def table_app_valid_strata(df, path):
    """Stability by number of valid completions per variant."""
    def cells(r):
        v = r["valid_strata"]
        if not v:
            return None
        st = v["strata"]
        n0 = (r["file_stats"] or {}).get("invalid")
        return ([str(n0) if n0 is not None else "--"] + [str(st[k]["n_variants"]) for k in ("1", "2", "3")]
                + [pct(st[k]["flip_vs_persona_mode"]) if st[k]["flip_vs_persona_mode"] is not None else "--"
                   for k in ("1", "2", "3")]
                + [pct(v["uniform_three_valid"]["flip"]), pct(v["uniform_one_completion"]["flip"]),
                   pct(r["flip_rate"])])

    header = [r" & & \multicolumn{4}{c}{Variants by valid completions} & \multicolumn{3}{c}{Off-mode rate by stratum} & "
              r"\multicolumn{3}{c}{Flip rate $\phi$} \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
              r"Model & Size & 0 & 1 & 2 & 3 & 1 & 2 & 3 & Three valid & One completion & Table~\ref{tab:dispersion} \\"]
    write_table(path, CAPTIONS["valid_strata"], "tab:app_valid_strata", "ll" + "r" * 10, header,
                model_rows(df, cells), wide=True)


def table_app_dispersion_extra(df, path):
    """Dispersion metrics moved out of Table 1: MAD, personas above 50%, flip rate with invalid as flips."""
    def cells(r):
        flip, files = r["flip_summary"], r["file_stats"]
        return [fmt(r["mean_mad"], 2), str(flip.get("n_personas_over_threshold", "--")),
                pct(r["flip_cons"]), pct(files.get("pct_invalid") or 0)]

    header = [r"Model & Size & MAD & \# Pers.\ $\phi>50\%$ & $\phi^{*}$ & Inv.\ \\"]
    write_table(path, CAPTIONS["dispersion_extra"], "tab:app_dispersion_extra", "ll" + "rrrr", header,
                model_rows(df, cells))


def table_app_external(df, ext, path, checks=None):
    """Main results on the transcripts of a second elicitation strategy."""
    def cells(r):
        m = r["model"]
        if not ext or m not in ext:
            return None
        e = ext[m]
        fv = sub(e, "variance_components", "factor_variance") or {}
        ratio = lambda d: sub(d, "sampling_noise", "reproducible_fraction")  # noqa: E731
        flip = lambda s: fmt_ci(100 * s["category_flip_rate"], [100 * v for v in s["stability_ci"]["mean_flip_ci"]], 1)  # noqa: E731
        so = sub(checks, "symptom_variance_run2_over_run1", m, "ratio") or {}
        return [flip({"category_flip_rate": r["flip_rate"], "stability_ci": r["stab_ci"]}), flip(e),
                fmt(fv.get("symptom_order"), 2), fmt(fv.get("descriptor_order"), 2), fmt(fv.get("patient_name"), 2),
                fmt_ci(so.get("est"), so.get("ci")),
                fmt(r["noise"]["reproducible_fraction"] if r["noise"] else None, 2), fmt(ratio(e), 2),
                f"{sub(r['erisk_all'], 'bias'):+.1f}", f"{sub(e, 'erisk_metrics', 'all_conditions', 'bias'):+.1f}"]

    header = [r" & & \multicolumn{2}{c}{Flip rate (\%)} & \multicolumn{3}{c}{Variance, Run 2} & Symptom & "
              r"\multicolumn{2}{c}{Ratio} & \multicolumn{2}{c}{Bias} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
              r"Model & Size & Run 1 & Run 2 & Symptom & Descriptor & Name & R2/R1 & Run 1 & Run 2 & Run 1 & Run 2 \\"]
    write_table(path, CAPTIONS["external"], "tab:app_external", "ll" + "r" * 10, header, model_rows(df, cells),
                wide=True)


def table_app_zero_coverage(df, path):
    """Items scored 0 against what the gold profiles imply."""
    def cells(r):
        z = r["zero_cov"]
        er = r["erisk_all"] or {}
        if not z or er.get("bias") is None:
            return None
        return [f"{er['bias']:+.1f}", fmt(z["zero_items"], 1), pct(z["key_at_zero"], 0), pct(z["gold_unreachable"], 0)]

    header = [r"Model & Size & Bias & Items at 0 & Key symptoms at 0 & Gold total unreachable \\"]
    write_table(path, CAPTIONS["zero_coverage"], "tab:app_zero_coverage", "ll" + "rrrr", header,
                model_rows(df, cells))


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
                g(10, "ashr", 3),
                "--" if n90 is None else str(n90), f"{bias:+.1f}", pct(share, 0)]

    header = [r" & & \multicolumn{3}{c}{Agreement} & \multicolumn{3}{c}{Accuracy, $n{=}10$} & & \multicolumn{2}{c}{Systematic error} \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){10-11}",
              r"Model & Size & $n{=}1$ & $n{=}5$ & $n{=}10$ & DCHR & ADODL & ASHR & $n_{0.9}$ & Bias & Bias/MAE \\"]
    write_table(path, CAPTIONS["rq4_all"], "tab:rq4", "ll" + "r" * 9, header, model_rows(df, cells), wide=True)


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
                        fontsize=fontsize, color=color_fn(matrix[i, j]))


def panel_label(ax, tag):
    ax.set_title(f"({tag})", loc="left", fontsize=8, fontweight="bold")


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
        stats.append({**r["score_distribution"], "label": r["size_label"]})
        colors.append(FAMILY_COLORS[r["family"]])
    positions = [0] + [i + 1.5 for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(0.8 * TEXT_WIDTH, 3.3))
    for low, high, color, _ in SEVERITY_BANDS:
        ax.axhspan(low, high, color=color, zorder=0, linewidth=0)
    for cut in CUT_EDGES:
        ax.axhline(cut, color="0.55", linewidth=0.6, linestyle="--", zorder=1)
    ax.axvline(0.75, color="0.7", linewidth=0.8, linestyle=":", zorder=1)
    boxes = ax.bxp(stats, positions=positions, showfliers=True, patch_artist=True, zorder=3, widths=0.55,
                   flierprops=dict(marker="o", markersize=2.2, markerfacecolor="none", markeredgecolor="0.45", markeredgewidth=0.5, alpha=0.5),
                   medianprops=dict(color="black", linewidth=1.4), whiskerprops=dict(color="0.3", linewidth=1.0),
                   capprops=dict(color="0.3", linewidth=1.0), boxprops=dict(linewidth=1.0, edgecolor="0.25"))
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax.set_ylabel("BDI-II total score")
    ax.set_ylim(-2, 65)
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    # family names under the size labels, centred on each family
    fam_pos = {}
    for pos, (_, r) in zip(positions[1:], df.iterrows()):
        fam_pos.setdefault(r["family"], []).append(pos)
    for fam, ps in fam_pos.items():
        ax.text(np.mean(ps), -0.11, fam, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    band_axis = ax.twinx()
    band_axis.set_ylim(ax.get_ylim())
    band_axis.set_yticks([(lo + hi) / 2 for lo, hi, _, _ in SEVERITY_BANDS])
    band_axis.set_yticklabels([name for *_, name in SEVERITY_BANDS], fontsize=7, color="0.3")
    band_axis.tick_params(length=0)
    for spine in band_axis.spines.values():
        spine.set_visible(False)
    save_figure(fig, path)


def fig_flip_distance(df, cross, path):
    """Flip rate of each persona-model pair against the distance of its mean score to the nearest
    cut-off (a) and against transcript length (b)."""
    fd = (cross or {}).get("flip_distance") or {}
    pairs = pd.DataFrame(fd.get("pairs") or [])
    if pairs.empty:
        raise ValueError("flip_distance pairs missing in the summary")
    meta = df.set_index("model")[["family", "tier"]]
    pairs = pairs.join(meta, on="model")
    markers = {"Small": "o", "Medium": "s", "Large": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(0.85 * TEXT_WIDTH, 2.7), sharey=True)
    panels = (("dist_to_cut", "Distance to the nearest cut-off (points)",
               fd.get("spearman_dist_flip_pooled")),
              ("words", "Transcript length (words)", fd.get("spearman_words_flip_pooled")))
    for ax, (col, xlabel, rho), tag in zip(axes, panels, "ab"):
        ax.grid(color="0.9", linewidth=0.6, zorder=0)
        for (fam, tier), g in pairs.groupby(["family", "tier"]):
            ax.scatter(g[col], g["flip"] * 100, s=16, marker=markers.get(tier, "o"),
                       color=FAMILY_COLORS[fam], alpha=0.8, edgecolor="white", linewidth=0.3, zorder=3)
        ax.set_xlabel(xlabel)
        if rho:
            ax.set_title(rf"Spearman $\rho={rho['rho']:.2f}$", loc="right", fontsize=7)
        panel_label(ax, tag)
    axes[0].set_ylabel(r"Flip rate $\phi_{p,m}$ (%)")
    handles = [Line2D([], [], color=FAMILY_COLORS[f], marker="o", linestyle="", markersize=5, label=f)
               for f in FAMILY_ORDER]
    handles += [Line2D([], [], color="0.4", marker=m, linestyle="", markersize=5, label=t)
                for t, m in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure(fig, path, tight=False)


def fig_factor_variance(df, path):
    """Factor variance per model and perturbation factor with 95% persona-bootstrap intervals."""
    x, width = np.arange(len(df)), 0.26
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.0))
    ax.grid(axis="y", color="0.88", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for i, f in enumerate(FACTORS):
        est = np.array([sub(r["vc"], "factor_variance", f) or np.nan for _, r in df.iterrows()])
        ci = np.array([sub(r["vc"], "factor_variance_ci", f) or [np.nan, np.nan] for _, r in df.iterrows()])
        err = np.vstack([np.clip(est - ci[:, 0], 0, None), np.clip(ci[:, 1] - est, 0, None)])
        ax.bar(x + (i - 1) * width, est, width, yerr=err, label=FACTOR_LABELS[f], color=FACTOR_COLORS[f],
               edgecolor="none", error_kw=dict(lw=0.6, capsize=1.2, ecolor="0.25"), zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(r, "\n") for _, r in df.iterrows()])
    ax.set_ylabel(r"Factor variance (points$^2$)")
    ax.legend(title="Perturbation", frameon=False, loc="upper left")
    save_figure(fig, path)


def fig_persona_instability(df, path, threshold=50.0):
    """Category flip rate per model (rows) and persona (columns, ordered by ascending gold BDI-II;
    vertical lines separate the gold severity categories). Cells above `threshold` are outlined."""
    personas = persona_order(df)
    flip = np.array([[r["flip_by_persona"].get(pid, np.nan) * 100 for pid in personas] for _, r in df.iterrows()])
    gold = df.iloc[0]["per_persona"]
    gold_cat = [int(np.searchsorted(CUT_EDGES, gold[pid]["gold_bdi"])) for pid in personas]
    n_p, n_m = len(personas), len(df)

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.26 * n_m + 1.3))
    img = ax.imshow(flip, cmap=CMAP_FLIP, aspect="auto", vmin=0, vmax=100)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels([model_label(r) for _, r in df.iterrows()])
    ax.set_xticks(range(n_p))
    ax.set_xticklabels([persona_name(p) for p in personas], rotation=60, ha="right")

    def text_color(value):
        red, green, blue, _ = img.cmap(img.norm(value))
        return "white" if 0.299 * red + 0.587 * green + 0.114 * blue < 0.45 else "black"

    annotate_cells(ax, flip, "{:.1f}", text_color, fontsize=5.5)
    cell_grid(ax, n_m, n_p)
    for i, j in zip(*np.where(flip > threshold)):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=0.9, zorder=4))
    bounds = [0] + [j for j in range(1, n_p) if gold_cat[j] != gold_cat[j - 1]] + [n_p]
    for j in bounds[1:-1]:
        ax.axvline(j - 0.5, color="black", linewidth=1.2)
    for a, b in zip(bounds[:-1], bounds[1:]):
        ax.text((a + b - 1) / 2, -0.7, SEVERITY_BANDS[gold_cat[a]][3], ha="center", va="bottom", fontsize=7)
    cb = fig.colorbar(img, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% variants outside\nmodal category", fontsize=7)
    cb.ax.tick_params(labelsize=FS_SMALL)
    cb.ax.axhline(threshold, color="black", linewidth=0.8)
    ax.tick_params(length=0)
    save_figure(fig, path)


def fig_averaging(df, path):
    """Agreement, DCHR, ADODL and ASHR as a function of the number of averaged variants (mean aggregator)."""
    panels = (("agreement", "Agreement"), ("dchr", "DCHR"), ("adodl", "ADODL"), ("ashr", "ASHR"))
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.6), sharex=True)
    for ax, (metric, ylabel), tag in zip(axes.flat, panels, "abcd"):
        for _, r in df.iterrows():
            pool = r["avg_all"]
            if not pool:
                continue
            pts = sorted((int(n), v["mean"][metric]) for n, v in pool["ns"].items() if v["mean"].get(metric) is not None)
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=FAMILY_COLORS[r["family"]], linestyle=TIER_LINESTYLES[r["tier"]],
                    marker="o", markersize=2.5, linewidth=1.1)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 40])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.grid(color="0.92", linewidth=0.6)
        ax.set_ylabel(ylabel)
        panel_label(ax, tag)
    for ax in axes[1]:
        ax.set_xlabel("Number of aggregated variants ($n$)")
    fig.legend(handles=family_tier_legend_handles(), loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, path, tight=False)


# Figures: appendix

def fig_app_symptom_delta(df, path):
    matrix = np.array([[r["symptom_delta"].get(s) for s in BDI_SYMPTOMS] for _, r in df.iterrows()], dtype=float)
    vmax = np.nanmax(np.abs(matrix))
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.26 * len(df) + 1.9))
    image = ax.imshow(matrix, cmap=CMAP_DELTA, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    ax.set_xticks(range(len(BDI_SYMPTOMS)))
    ax.set_xticklabels(BDI_SYMPTOMS, rotation=60, ha="right")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([model_label(r) for _, r in df.iterrows()])
    ax.tick_params(length=0)
    annotate_cells(ax, np.where(np.abs(matrix) < 0.005, 0.0, matrix), "{:.2f}",
                   lambda v: "white" if abs(v) > 0.6 * vmax else "black", fontsize=5)
    cell_grid(ax, *matrix.shape)
    # Same sign convention as the descriptor effect in Table 2 (V2 - V1).
    cb = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(r"Mean $\Delta$ ($V_2 - V_1$)", fontsize=7)
    cb.ax.tick_params(labelsize=FS_SMALL)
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
    parser.add_argument("--decoding_dir", default="results/summaries",
                        help="summaries of the decoding control (greedy.json, temp_0.2.json, temp_0.5.json)")
    args = parser.parse_args()

    tables, figures = Path(args.outdir) / "tables", Path(args.outdir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    remove_obsolete(tables, OBSOLETE_TABLES)
    remove_obsolete(figures, OBSOLETE_FIGURES)
    df, cross = load_models(Path(args.input))
    dec_dir = Path(args.decoding_dir)
    decoding = {k: load_models(dec_dir / f)[0] for k, f in
                (("greedy", "greedy.json"), ("0.2", "temp_0.2.json"), ("0.5", "temp_0.5.json"))
                if (dec_dir / f).exists()}
    ablation = load_models(dec_dir / "no_zero_rule.json")[0] if (dec_dir / "no_zero_rule.json").exists() else None
    changes_path = dec_dir / "zero_rule_ablation.json"
    changes = json.loads(changes_path.read_text(encoding="utf-8")) if changes_path.exists() else None
    fixed_path = dec_dir / "fixed_prompt.json"
    fixed = json.loads(fixed_path.read_text(encoding="utf-8")) if fixed_path.exists() else None
    new_path = dec_dir / "new_variants.json"
    new = json.loads(new_path.read_text(encoding="utf-8")) if new_path.exists() else None
    ext_path = dec_dir / "external_run2.json"
    ext = json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.exists() else None
    serving_path = dec_dir / "serving_stack.json"
    serving = json.loads(serving_path.read_text(encoding="utf-8")) if serving_path.exists() else None
    checks_path = dec_dir / "interval_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else None

    jobs = [ 
        # Main text: tables
        ("overview_dispersion", table_overview_dispersion, (df, tables / "overview_dispersion.tex")),
        ("rq1_factor_variance", table_rq1_factor_variance, (df, tables / "rq1_factor_variance.tex")),
        ("rq1_noise_floor", table_rq1_noise, (df, tables / "rq1_noise_floor.tex", serving, checks)),
        ("rq1_decoding", table_decoding, (df, decoding, tables / "rq1_decoding.tex")),
        ("rq3_erisk_metrics", table_erisk_metrics, (df, cross, tables / "rq3_erisk_metrics.tex")),
        ("rq3_consistency_accuracy", table_rq3_consistency_accuracy,
         (cross, tables / "rq3_consistency_accuracy.tex")),
        ("rq3_zero_rule", table_zero_rule, (df, ablation, changes, tables / "rq3_zero_rule.tex")),
        ("rq4_averaging_all", table_averaging, (df, tables / "rq4_averaging_all.tex")),
        ("rq4_fixed_prompt", table_fixed_prompt, (df, fixed, tables / "rq4_fixed_prompt.tex")),
        # Main text: figures
        ("overview_score_distribution", fig_score_distribution, (df, figures / "overview_score_distribution.png")),
        ("rq1_factor_variance_fig", fig_factor_variance, (df, figures / "rq1_factor_variance.png")),
        ("rq1_persona_instability", fig_persona_instability, (df, figures / "rq1_persona_instability.png")),
        ("rq4_averaging_all_fig", fig_averaging, (df, figures / "rq4_averaging_all.png")),
        ("rq1_flip_distance", fig_flip_distance, (df, cross, figures / "rq1_flip_distance.png")),
        # Appendix
        ("app_variance_decomposition", table_app_variance_decomposition,
         (df, tables / "app_variance_decomposition.tex")),
        ("app_rq3_pairs", table_app_rq3_pairs, (cross, tables / "app_rq3_pairs.tex")),
        ("app_valid_strata", table_app_valid_strata, (df, tables / "app_valid_strata.tex")),
        ("app_dispersion_extra", table_app_dispersion_extra, (df, tables / "app_dispersion_extra.tex")),
        ("app_zero_coverage", table_app_zero_coverage, (df, tables / "app_zero_coverage.tex")),
        ("app_external", table_app_external, (df, ext, tables / "app_external.tex", checks)),
        ("rq2_tiers", table_rq2_tiers, (df, tables / "rq2_tiers.tex")),
        ("rq4_new_variants", table_new_variants, (df, new, tables / "rq4_new_variants.tex")),
        ("app_symptom_descriptor_delta", fig_app_symptom_delta,
         (df, figures / "app_symptom_descriptor_delta.png")),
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