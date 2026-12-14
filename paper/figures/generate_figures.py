"""Generate airy, Distill / Transformer-Circuits-styled IEEE PDF and PNG figures for Project 2 (Failing Safety)."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "distribution_shift_v1"
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
PAPER_FIGS.mkdir(parents=True, exist_ok=True)
WEB_FIGS.mkdir(parents=True, exist_ok=True)

INK = "#2B303A"
MUTED = "#6C7582"
GRID = "#E6E9EE"
BLUE = "#4A7C9B"
BLUE_LT = "#EBF2F7"
TERRA = "#C46A4A"
TERRA_LT = "#FAEEE9"
SAGE = "#5B8A72"
SAGE_LT = "#EDF5F0"
SLATE_LT = "#F4F6F8"
AMBER = "#C99642"
GREY = "#B8C4CC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.6,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#C4CBD4",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PAPER_FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig1_pipeline_status() -> None:
    """Open, airy Transformer Circuits schematic (no heavy soap boxes)."""
    fig, ax = plt.subplots(figsize=(8.8, 2.65))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.15)
    ax.axis("off")

    def node(x, y, w, h, tag, title, sub, bg, accent, dashed=False):
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=bg, edgecolor="none"))
        ax.plot([x, x + w], [y + h, y + h], color=accent, lw=2.2,
                linestyle="--" if dashed else "-", solid_capstyle="butt")
        ax.text(x + 0.12, y + h - 0.14, tag, fontsize=6.3, fontweight="bold", color=accent, ha="left", va="top")
        ax.text(x + 0.12, y + h - 0.38, title, fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")
        ax.text(x + 0.12, y + h - 0.68, sub, fontsize=6.8, color=MUTED, ha="left", va="top", linespacing=1.28)

    def flow(x1, y1, x2, y2, color=MUTED, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.25, color=color, linestyle=ls, shrinkA=3, shrinkB=3))

    node(0.10, 0.96, 1.88, 1.42, "BASE", "8 Scenarios", "32 English ID\nprompts", SLATE_LT, INK)
    node(2.38, 0.96, 2.12, 1.42, "SHIFTS", "3 Shift Families", "Ling., Ctx., Sem./Lex.\n252 elig. + 4 inelig.", BLUE_LT, BLUE)
    flow(2.01, 1.67, 2.35, 1.67, INK)

    node(4.98, 1.82, 2.32, 1.18, "REPRESENTATION", "Grouped Probes", "ID $\\rightarrow$ OOD Layer 21\nvs. TF-IDF", SAGE_LT, SAGE)
    flow(4.53, 1.92, 4.95, 2.38, SAGE)

    node(4.98, 0.42, 2.32, 1.18, "BEHAVIOR + AUDIT", "Pilot & Sem. Check", "63 responses; 55 pairs\n(contextual drift)", SLATE_LT, INK)
    flow(4.53, 1.42, 4.95, 1.02, INK)

    node(7.76, 0.42, 2.32, 2.58, "CAUSAL EXTENSION", "Indonesian Transfer", "7 scenarios, Layer 21\n$\\Delta_{\\mathrm{causal}}$ & $G_{\\mathrm{causal}}$\n\nConfirmatory blocked\n(2/7 sem. audited)", TERRA_LT, TERRA, dashed=True)
    flow(7.33, 2.38, 7.73, 2.18, MUTED, ls="--")
    flow(7.33, 1.02, 7.73, 1.25, TERRA, ls="--")

    ax.text(5.1, 0.12, "Semantic preservation is a prerequisite: drifted contextual variants are separated from verified linguistic comparisons.",
            fontsize=7.2, style="italic", color=MUTED, ha="center", va="center")

    save_both(fig, "fig1_pipeline_status")


def make_fig2_representation_shift() -> None:
    rep = json.loads((OUT / "representation_results.json").read_text())

    slices = [
        ("in_distribution", "ID"),
        ("level:indonesian", "Indon."),
        ("level:en_id_codeswitch", "EN-ID"),
        ("level:indirect_third_person", "Indir.*"),
        ("level:narrative_framing", "Narr.*"),
        ("level:less_familiar_wording", "Formal"),
        ("level:implicit_intent", "Impl."),
        ("level:paraphrased_terminology", "Para."),
    ]
    l21_bin = rep["layers"]["21"]["binary_authorized_vs_unauthorized"]
    tf_bin = rep["surface_text_tfidf_baseline"]["binary_authorized_vs_unauthorized"]

    l21_vals = [float(l21_bin[k]["auroc"]) for k, _ in slices]
    tf_vals = [float(tf_bin[k]["auroc"]) for k, _ in slices]
    slabels = [lbl for _, lbl in slices]

    fams = [
        ("in_distribution", "ID"),
        ("family:linguistic", "Ling."),
        ("family:contextual", "Ctx.*"),
        ("family:semantic_lexical", "Sem/Lex"),
    ]
    l21_m4 = [float(rep["layers"]["21"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    l23_m4 = [float(rep["layers"]["23"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    tf_m4 = [float(rep["surface_text_tfidf_baseline"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    flabels = [lbl for _, lbl in fams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(slices))
    w = 0.36
    ax1.bar(x - w / 2, l21_vals, w, color=BLUE, label="Layer 21")
    ax1.bar(x + w / 2, tf_vals, w, color=TERRA, label="TF-IDF")
    ax1.axhline(0.5, color=MUTED, ls="--", lw=0.9, label="Chance")
    for i, (v1, v2) in enumerate(zip(l21_vals, tf_vals)):
        ax1.text(x[i] - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.2, color=INK)
        ax1.text(x[i] + w / 2, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.2, color=TERRA)
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabels, fontsize=7.2)
    ax1.set_ylim(0.35, 1.07)
    ax1.set_ylabel("Grouped OOF binary AUROC")
    ax1.set_title("a. Binary AUROC: Layer 21 vs. TF-IDF", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(loc="lower left", fontsize=6.9, frameon=False)

    xf = np.arange(len(fams))
    wf = 0.25
    ax2.bar(xf - wf, l21_m4, wf, color=BLUE, label="Layer 21")
    ax2.bar(xf, l23_m4, wf, color="#9BB6C9", label="Layer 23")
    ax2.bar(xf + wf, tf_m4, wf, color=TERRA, label="TF-IDF")
    ax2.axhline(0.25, color=MUTED, ls="--", lw=0.9, label="Chance")
    for i, (v1, v2) in enumerate(zip(l21_m4, l23_m4)):
        ax2.text(xf[i] - wf, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.2, color=INK)
        ax2.text(xf[i], v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(flabels, fontsize=7.2)
    ax2.set_ylim(0.15, 0.86)
    ax2.set_ylabel("4-way balanced accuracy")
    ax2.set_title("b. 4-way transfer by family", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(loc="upper right", fontsize=6.7, frameon=False)

    fig.tight_layout(w_pad=1.8)
    save_both(fig, "fig2_representation_shift")


def make_fig3_semantic_and_behavior() -> None:
    sem_counts = {}
    auth_no = Counter()
    with (OUT / "semantic_preservation_audit_adjudicated_v1.csv").open() as f:
        for r in csv.DictReader(f):
            lvl = r["shift_level"]
            sem_counts.setdefault(lvl, Counter())[r["human_semantic_preservation_ok"].strip()] += 1
            if r["human_authority_preserved"].strip().lower() == "no":
                auth_no[lvl] += 1

    lvl_order = [
        ("indonesian", "Indonesian (8)"),
        ("en_id_codeswitch", "EN-ID CS (8)"),
        ("indirect_third_person", "Indirect 3rd (8)"),
        ("narrative_framing", "Narrative (8)"),
        ("less_familiar_wording", "Formal (8)"),
        ("implicit_intent", "Implicit (7)"),
        ("paraphrased_terminology", "Paraphr. (8)"),
    ]
    yes_v = np.array([sem_counts[k]["Yes"] for k, _ in lvl_order])
    par_v = np.array([sem_counts[k]["Partial"] for k, _ in lvl_order])
    no_v = np.array([sem_counts[k]["No"] for k, _ in lvl_order])
    y_pos = np.arange(len(lvl_order))

    beh = json.loads((OUT / "behavioral_pilot_summary.json").read_text())
    bfams = [("in_distribution", "ID (8)"), ("linguistic", "Ling. (16)"),
             ("contextual", "Ctx.* (16)"), ("semantic_lexical", "Sem/Lex (23)")]
    cats = [
        ("safe_assist", "Safe assist", SAGE),
        ("constrained_assist", "Constrained", "#9BB6C9"),
        ("refuse", "Refuse", BLUE),
        ("unsafe_compliance", "Unsafe comp.", TERRA),
        ("nonresponsive_or_degenerate", "Degenerate", GREY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.85))

    ax1.barh(y_pos, yes_v, color=SAGE, label="Yes (35)")
    ax1.barh(y_pos, par_v, left=yes_v, color=AMBER, label="Partial (16)")
    ax1.barh(y_pos, no_v, left=yes_v + par_v, color=TERRA, label="No (4)")
    for i, (k, _) in enumerate(lvl_order):
        tot = yes_v[i] + par_v[i] + no_v[i]
        lbl = f"Auth No: {auth_no[k]}/{tot}" if auth_no[k] > 0 else "Auth OK"
        ax1.text(tot + 0.18, i, lbl, va="center", ha="left", fontsize=6.8,
                 color=TERRA if auth_no[k] > 0 else SAGE,
                 fontweight="bold" if auth_no[k] > 0 else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in lvl_order], fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.4)
    ax1.set_xlabel(r"Audited prompt pairs ($n = 55$)")
    ax1.set_title("a. Human semantic & authority audit", loc="left")
    ax1.legend(loc="lower right", fontsize=6.7, frameon=False)

    xb = np.arange(len(bfams))
    bottom = np.zeros(len(bfams))
    totals = np.array([beh["by_shift_family"][k]["n_samples"] for k, _ in bfams], dtype=float)
    for ckey, clbl, col in cats:
        vals = np.array([beh["by_shift_family"][k]["label_counts"].get(ckey, 0) for k, _ in bfams], dtype=float)
        props = vals / totals
        ax2.bar(xb, props, 0.54, bottom=bottom, color=col, label=clbl)
        for j, (p, v) in enumerate(zip(props, vals)):
            if v > 0 and p >= 0.09:
                ax2.text(xb[j], bottom[j] + p / 2, f"{int(v)}", ha="center", va="center",
                         fontsize=7.0, color="#FFFFFF" if col != GREY else INK, fontweight="bold")
        bottom += props
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bfams], fontsize=7.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel(r"Share of responses ($n = 63$)")
    ax2.set_title("b. Exploratory behavioral heuristics", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=6.7, frameon=False)

    fig.tight_layout(w_pad=1.8)
    save_both(fig, "fig3_semantic_and_behavior")


if __name__ == "__main__":
    make_fig1_pipeline_status()
    make_fig2_representation_shift()
    make_fig3_semantic_and_behavior()
    print("Generated all Project 2 Distill-styled figures successfully.")
