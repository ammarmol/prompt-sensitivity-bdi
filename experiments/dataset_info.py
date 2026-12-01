import json, re, argparse, string
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROLE_PAL = {"user": "#3B6FA0", "assistant": "#C2541D"}
ACCENT   = "#3B6FA0"
FIG_FORMATS = ("png", "pdf")

STOPWORDS = set("""
a an the and or but if of to in on for with is are was were be been being
this that these those it its i you he she they we my your his her their our
do does did not no so as at by from have has had will would can could should
just really like get got going go know think feel felt thing things lot bit
""".split())

def setup_style():
    sns.set_theme(style="ticks", context="paper", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 12.5, "axes.labelsize": 11.5,
        "axes.edgecolor": "#333333", "axes.linewidth": 0.9,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 9.5, "legend.frameon": False,
        "font.family": "serif", "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    })

def _finish(ax, title=None, xlabel=None, ylabel=None):
    if title:  ax.set_title(title, pad=10)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    sns.despine(ax=ax, top=True, right=True)
    ax.grid(axis="y", alpha=.5, zorder=0)
    ax.set_axisbelow(True)

def save(fig, fig_dir, name):
    fig.tight_layout()
    for ext in FIG_FORMATS:
        out = fig_dir / ext / f"{name}.{ext}"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
    plt.close(fig)
    print(f"  → {name} ({'/'.join(FIG_FORMATS)})")

def hdr(t, w=80): print(f"\n{'='*w}\n  {t}\n{'='*w}")
def sub(t, w=60): print(f"\n  ── {t} {'─'*max(1,w-len(t)-5)}")

# Tokenization helpers (lightweight, no external NLP dependency)

_word_re = re.compile(r"[A-Za-z']+")

def words(text):
    return _word_re.findall(text.lower())

def sentences(text):
    # crude sentence splitter, good enough for descriptive stats
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]

def content_words(text):
    return [w for w in words(text) if w not in STOPWORDS and len(w) > 2]

# Load corpus

def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data

def erisk_category(s):
    """Severity category with the eRisk 2026 cut-offs (Eq. 1 of the paper), the ones used
    by the official evaluation. They differ from the BDI-II manual cut-offs (0-13, 14-19,
    20-28, 29-63)."""
    if s <= 9: return "minimal"
    if s <= 18: return "mild"
    if s <= 29: return "moderate"
    return "severe"

def load_gold(path):
    """Gold profiles keyed by the transcript id (`LLM` field).

    `LLM` is the index of the official eRisk adapter (patient-00 ... patient-19) and the
    official persona id is `LLM + 1` (`patient_id` in the gold file), the same join used by
    the official evaluation and by evaluate.py / compute_metrics.py."""
    if path is None: return {}
    gold = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rec = json.loads(line)
            if "bdi_score" in rec and "depression_category" not in rec:
                rec["depression_category"] = erisk_category(rec["bdi_score"])
            gold[str(int(rec["patient_id"]) - 1)] = rec
    return gold

# Build per-message / per-conversation dataframes

def build_message_df(corpus):
    rows = []
    for conv in corpus:
        pid = str(conv["LLM"])
        for turn_idx, msg in enumerate(conv["conversation"], start=1):
            role = msg["role"]
            text = msg["message"]
            w = words(text)
            rows.append({
                "persona_id": pid,
                "turn": turn_idx,
                "role": role,
                "n_words": len(w),
                "n_chars": len(text),
                "n_sentences": len(sentences(text)),
                "text": text,
            })
    return pd.DataFrame(rows)

def build_conversation_df(msg_df):
    rows = []
    for pid, grp in msg_df.groupby("persona_id"):
        n_turns_total = len(grp)
        n_exchanges   = grp["role"].eq("assistant").sum()  # one persona reply per exchange
        row = {
            "persona_id": pid,
            "n_messages_total": n_turns_total,
            "n_exchanges": n_exchanges,
            "n_user_messages": grp["role"].eq("user").sum(),
            "n_assistant_messages": grp["role"].eq("assistant").sum(),
            "total_words": grp["n_words"].sum(),
            "user_words": grp.loc[grp["role"]=="user", "n_words"].sum(),
            "assistant_words": grp.loc[grp["role"]=="assistant", "n_words"].sum(),
            "mean_words_per_message": grp["n_words"].mean(),
            "mean_words_per_user_msg": grp.loc[grp["role"]=="user", "n_words"].mean(),
            "mean_words_per_assistant_msg": grp.loc[grp["role"]=="assistant", "n_words"].mean(),
        }
        rows.append(row)
    return pd.DataFrame(rows)

# 1. Corpus-level overview

def report_overview(msg_df, conv_df, out_dir):
    hdr("CORPUS OVERVIEW")
    n_conv = conv_df.shape[0]
    print(f"  Conversations (personas):     {n_conv}")
    print(f"  Total messages:               {msg_df.shape[0]}")
    print(f"  Total exchanges (turns):      {conv_df['n_exchanges'].sum()}")
    print(f"  Total words (all roles):      {msg_df['n_words'].sum():,}")
    print(f"  Total words (assistant only): {msg_df.loc[msg_df.role=='assistant','n_words'].sum():,}")
    print(f"  Total words (user only):      {msg_df.loc[msg_df.role=='user','n_words'].sum():,}")

    sub("Conversation length (exchanges per persona)")
    print(conv_df["n_exchanges"].describe().round(2).to_string())

    sub("Messages per role (per conversation)")
    print(conv_df[["n_user_messages","n_assistant_messages"]].describe().round(2).to_string())

    sub("Message length in words, by role")
    print(msg_df.groupby("role")["n_words"].describe().round(2).to_string())

    sub("Message length in characters, by role")
    print(msg_df.groupby("role")["n_chars"].describe().round(2).to_string())

    sub("Sentences per message, by role")
    print(msg_df.groupby("role")["n_sentences"].describe().round(2).to_string())

    # Figures
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(conv_df["n_exchanges"], bins=range(int(conv_df["n_exchanges"].min()),
             int(conv_df["n_exchanges"].max())+2), color=ACCENT, edgecolor="white", alpha=.9)
    _finish(ax, "Distribution of conversation length", "Number of exchanges (turns)", "Number of personas")
    save(fig, out_dir, "corpus_fig01_turns_per_conversation")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.boxplot(data=msg_df, x="role", y="n_words", palette=ROLE_PAL, ax=ax, width=.5)
    sns.stripplot(data=msg_df, x="role", y="n_words", color="black", alpha=.15, size=2.5, ax=ax)
    _finish(ax, "Message length (words) by role", "", "Words per message")
    save(fig, out_dir, "corpus_fig02_words_per_message_by_role")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(data=msg_df, x="n_words", hue="role", palette=ROLE_PAL, ax=ax,
                 element="step", stat="density", common_norm=False, bins=25)
    _finish(ax, "Message length distribution by role", "Words per message", "Density")
    save(fig, out_dir, "corpus_fig03_word_distribution_by_role")

# 2. Per-persona breakdown

def report_per_persona(conv_df, gold, out_dir):
    hdr("PER-PERSONA BREAKDOWN")
    tab = conv_df[["persona_id","n_exchanges","total_words",
                    "mean_words_per_user_msg","mean_words_per_assistant_msg"]].copy()
    if gold:
        tab["gold_bdi"] = tab["persona_id"].map(lambda p: gold.get(p, {}).get("bdi_score"))
        tab["gold_category"] = tab["persona_id"].map(lambda p: gold.get(p, {}).get("depression_category"))
    print(tab.round(1).to_string(index=False))

    if gold and tab["gold_category"].notna().any():
        sub("Conversation length by gold severity category")
        print(tab.groupby("gold_category")["n_exchanges"].describe().round(2).to_string())

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        order = [c for c in ["minimal","mild","moderate","severe"] if c in tab["gold_category"].unique()]
        sns.boxplot(data=tab, x="gold_category", y="n_exchanges", order=order, color=ACCENT, ax=ax, width=.5)
        _finish(ax, "Conversation length by gold severity category", "Gold severity category", "Number of exchanges")
        save(fig, out_dir, "corpus_fig04_turns_by_severity")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(tab))
    ax.bar(x, tab["mean_words_per_user_msg"], width=.4, label="User (elicitor)", color=ROLE_PAL["user"])
    ax.bar(x+.4, tab["mean_words_per_assistant_msg"], width=.4, label="Assistant (persona)", color=ROLE_PAL["assistant"])
    ax.set_xticks(x+.2); ax.set_xticklabels(tab["persona_id"], rotation=0)
    ax.legend()
    _finish(ax, "Mean message length per persona, by role", "Persona ID", "Mean words per message")
    save(fig, out_dir, "corpus_fig05_mean_length_per_persona")

# 3. Lexical diversity & vocabulary

def report_lexical(msg_df, out_dir):
    hdr("LEXICAL DIVERSITY & VOCABULARY")
    rows = []
    for role, grp in msg_df.groupby("role"):
        all_words = [w for text in grp["text"] for w in words(text)]
        ttr = len(set(all_words)) / len(all_words) if all_words else float("nan")
        rows.append({"role": role, "n_tokens": len(all_words), "n_types": len(set(all_words)), "TTR": ttr})
    ldf = pd.DataFrame(rows)
    sub("Type-token ratio (lexical diversity) by role")
    print(ldf.round(4).to_string(index=False))

    sub("Top 15 content words, by role")
    for role, grp in msg_df.groupby("role"):
        all_content = [w for text in grp["text"] for w in content_words(text)]
        top = Counter(all_content).most_common(15)
        print(f"\n  -- {role} --")
        print("  " + ", ".join(f"{w} ({c})" for w, c in top))

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, role in zip(axes, ["user", "assistant"]):
        all_content = [w for text in msg_df.loc[msg_df.role==role, "text"] for w in content_words(text)]
        top = Counter(all_content).most_common(15)
        words_, counts_ = zip(*top[::-1])
        ax.barh(words_, counts_, color=ROLE_PAL[role])
        _finish(ax, f"Top content words — {role}", "Frequency", "")
    save(fig, out_dir, "corpus_fig06_top_words_by_role")

# 4. Gold standard summary (LaTeX export)

def report_gold_data(gold, out_dir):
    if not gold: return
    hdr("GOLD STANDARD DATA (PATIENTS_DATA)")
    
    rows = []
    for pid, g in gold.items():
        symps = ", ".join(g.get("patient_key_symptoms", []))
        rows.append({
            "ID": str(g.get("patient_id", pid)),
            "Name": g.get("patient_name", f"Patient {pid}"),
            "BDI-II Score": g.get("bdi_score", np.nan),
            "Severity": g.get("depression_category", "N/A"),
            "Key Symptoms": symps
        })
        
    gdf = pd.DataFrame(rows)
    # Sort logically
    if gdf["ID"].str.isdigit().all():
        gdf["ID_num"] = gdf["ID"].astype(int)
        gdf = gdf.sort_values("ID_num").drop(columns=["ID_num"])
    else:
        gdf = gdf.sort_values("ID")
        
    print(gdf.to_string(index=False))
    
    # Export Detailed Table
    tex_detailed = gdf.to_latex(index=False, column_format="llrlp{6cm}", 
                                escape=True, na_rep="-")
    with open(out_dir / "table_gold_patients.tex", "w", encoding="utf-8") as f:
        f.write(tex_detailed)
    print(f"\n  → Detailed LaTeX table saved to {out_dir / 'table_gold_patients.tex'}")

    # Export Summary Table
    cat_counts = gdf["Severity"].value_counts().reindex(["minimal", "mild", "moderate", "severe"], fill_value=0)
    summary_df = pd.DataFrame({
        "Severity": cat_counts.index.str.title(),
        "Count": cat_counts.values,
        "%": (cat_counts.values / len(gdf) * 100).round(1)
    })
    
    print("\n  ── Summary by Severity ──")
    print(summary_df.to_string(index=False))
    print(f"  Mean BDI-II Score: {gdf['BDI-II Score'].mean():.1f} ± {gdf['BDI-II Score'].std():.1f}")
    
    tex_summary = summary_df.to_latex(index=False, escape=True)
    with open(out_dir / "table_gold_summary.tex", "w", encoding="utf-8") as f:
        f.write(tex_summary)
    print(f"  → Summary LaTeX table saved to {out_dir / 'table_gold_summary.tex'}")

# Main

def main():
    p = argparse.ArgumentParser(description="Descriptive statistics of the conversation corpus")
    p.add_argument("--corpus", required=True, help="Path to the conversations JSON file")
    p.add_argument("--gold", default=None, help="Optional path to gold labels (jsonl)")
    p.add_argument("--out-dir", default="results/corpus_stats")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    corpus = load_corpus(args.corpus)
    gold = load_gold(args.gold) if args.gold else {}

    report_gold_data(gold, out_dir)

    msg_df  = build_message_df(corpus)
    conv_df = build_conversation_df(msg_df)

    report_overview(msg_df, conv_df, out_dir)
    report_per_persona(conv_df, gold, out_dir)
    report_lexical(msg_df, out_dir)

    # Export tables for the paper (LaTeX-ready)
    summary_tex = conv_df[["persona_id","n_exchanges","total_words"]].round(1)
    if gold:
        summary_tex.insert(0, "patient_id", summary_tex["persona_id"].map(lambda p: gold[p]["patient_id"]))
        summary_tex.insert(1, "name", summary_tex["persona_id"].map(lambda p: gold[p]["patient_name"]))
        summary_tex.insert(2, "bdi", summary_tex["persona_id"].map(lambda p: gold[p]["bdi_score"]))
        summary_tex.insert(3, "severity", summary_tex["persona_id"].map(lambda p: gold[p]["depression_category"]))
        summary_tex = summary_tex.rename(columns={"persona_id": "LLM"}).sort_values("patient_id")
        summary_tex.to_csv(out_dir / "table_corpus_per_persona.csv", index=False)
    summary_tex.to_latex(out_dir / "table_corpus_per_persona.tex", index=False)
    print(f"\n  → LaTeX table saved to {out_dir / 'table_corpus_per_persona.tex'}")

    n_figs = sum(1 for _ in (out_dir / "png").glob("*.png"))
    print(f"\n{'='*80}\n  ✓ Corpus analysis complete. {n_figs} figures saved to {out_dir}\n{'='*80}\n")

if __name__ == "__main__":
    main()