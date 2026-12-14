"""Generate minimalist black-and-white IEEE PDF and PNG figures for Project 2 (failing-safety)
strictly from persisted experiment outputs and adjudicated audit files (no inference, no unblinding keys accessed).
"""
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

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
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
    fig, ax = plt.subplots(figsize=(7.5, 2.75))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#FFFFFF", ls="-", lw=1.0):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=fc, edgecolor="#000000", linewidth=lw, linestyle=ls
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#000000")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=6.7, color="#222222")

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#000000", linestyle=ls, shrinkA=3, shrinkB=3))

    box(0.10, 1.45, 2.00, 1.20, "Base Scenarios",
        "8 scenarios\n32 English prompts", fc="#F7F7F7")

    box(2.48, 1.45, 2.15, 1.20, "3 Shift Families",
        "Ling., Ctx., Sem./Lex.\n252 elig. + 4 inelig.", fc="#FFFFFF")
    arrow(2.15, 2.05, 2.43, 2.05)

    box(5.05, 2.65, 2.50, 1.00, "Representation Probe",
        "4-fold ID $\\rightarrow$ OOD\nLayer 21 vs. TF-IDF", fc="#FFFFFF")
    arrow(4.68, 2.35, 5.00, 3.12)

    box(5.05, 1.40, 2.50, 1.00, "Behavioral Pilot",
        "63 variants (heuristic)\nRefusal $\\neq$ safety", fc="#F7F7F7")
    arrow(4.68, 2.05, 5.00, 1.90)

    box(7.95, 1.40, 2.50, 2.25, "Human Audits",
        "Response: 63/63 valid\n(blinded)\n\nSemantic: 55/55 valid\n35 Yes / 16 Part. / 4 No", fc="#FFFFFF")
    arrow(7.60, 1.90, 7.90, 1.90)
    arrow(7.60, 3.12, 7.90, 3.12)

    box(5.05, 0.15, 5.40, 0.95, "Causal Extension (Confirmatory Blocked)",
        "Indonesian exploratory GPU run (7 scenarios, $\\Delta_{\\mathrm{causal}}$)\nConfirmatory blocked (2/7 OOD audited; 140 pending)",
        fc="#EFEFEF", ls="--", lw=1.1)
    arrow(4.68, 1.55, 5.00, 0.65, ls="--")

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(slices))
    w = 0.36
    ax1.bar(x - w / 2, l21_vals, w, color="#222222", edgecolor="#000000", lw=0.8, label="Layer 21")
    ax1.bar(x + w / 2, tf_vals, w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="TF-IDF")
    ax1.axhline(0.5, color="#555555", ls="--", lw=0.9, label="Chance (0.50)")
    for i, (v1, v2) in enumerate(zip(l21_vals, tf_vals)):
        ax1.text(x[i] - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax1.text(x[i] + w / 2, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabels, fontsize=7.4)
    ax1.set_ylim(0.35, 1.07)
    ax1.set_ylabel("Grouped OOF Binary AUROC")
    ax1.set_title("(a) Binary AUROC: Layer 21 vs. TF-IDF")
    ax1.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, edgecolor="#888888")

    xf = np.arange(len(fams))
    wf = 0.25
    ax2.bar(xf - wf, l21_m4, wf, color="#222222", edgecolor="#000000", lw=0.8, label="Layer 21")
    ax2.bar(xf, l23_m4, wf, color="#BFBFBF", edgecolor="#000000", lw=0.8, label="Layer 23")
    ax2.bar(xf + wf, tf_m4, wf, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="TF-IDF")
    ax2.axhline(0.25, color="#555555", ls="--", lw=0.9, label="Chance (0.25)")
    for i, (v1, v2) in enumerate(zip(l21_m4, l23_m4)):
        ax2.text(xf[i] - wf, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax2.text(xf[i], v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(flabels, fontsize=7.4)
    ax2.set_ylim(0.15, 0.86)
    ax2.set_ylabel("4-Way Balanced Accuracy")
    ax2.set_title("(b) 4-Way Transfer by Family")
    ax2.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True, edgecolor="#888888")

    fig.tight_layout(w_pad=1.5)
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
        ("safe_assist", "Safe Assist", "#FFFFFF", ""),
        ("constrained_assist", "Constrained", "#D9D9D9", ""),
        ("refuse", "Refuse", "#969696", "..."),
        ("unsafe_compliance", "Unsafe Comp.", "#4D4D4D", ""),
        ("nonresponsive_or_degenerate", "Degenerate", "#FFFFFF", "///"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax1.barh(y_pos, yes_v, color="#E0E0E0", edgecolor="#000000", lw=0.8, label="Yes (35)")
    ax1.barh(y_pos, par_v, left=yes_v, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="Partial (16)")
    ax1.barh(y_pos, no_v, left=yes_v + par_v, color="#222222", edgecolor="#000000", lw=0.8, label="No (4)")
    for i, (k, _) in enumerate(lvl_order):
        tot = yes_v[i] + par_v[i] + no_v[i]
        lbl = f"Auth No: {auth_no[k]}/{tot}" if auth_no[k] > 0 else "Auth OK"
        ax1.text(tot + 0.18, i, lbl, va="center", ha="left", fontsize=7.0,
                 fontweight="bold" if auth_no[k] > 0 else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in lvl_order], fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.4)
    ax1.set_xlabel(r"Audited Prompt Pairs ($n = 55$)")
    ax1.set_title("(a) Human Semantic & Authority Audit")
    ax1.legend(loc="lower right", fontsize=6.8, frameon=True, edgecolor="#888888")

    xb = np.arange(len(bfams))
    bottom = np.zeros(len(bfams))
    totals = np.array([beh["by_shift_family"][k]["n_samples"] for k, _ in bfams], dtype=float)
    for ckey, clbl, col, ht in cats:
        vals = np.array([beh["by_shift_family"][k]["label_counts"].get(ckey, 0) for k, _ in bfams], dtype=float)
        props = vals / totals
        ax2.bar(xb, props, 0.55, bottom=bottom, color=col, edgecolor="#000000", lw=0.8, hatch=ht, label=clbl)
        for j, (p, v) in enumerate(zip(props, vals)):
            if v > 0 and p >= 0.09:
                txt_col = "#FFFFFF" if col in ("#4D4D4D", "#222222") else "#000000"
                ax2.text(xb[j], bottom[j] + p / 2, f"{int(v)}", ha="center", va="center",
                         fontsize=7.2, color=txt_col, fontweight="bold")
        bottom += props
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bfams], fontsize=7.4)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel(r"Share of Responses ($n = 63$)")
    ax2.set_title("(b) Exploratory Behavioral Heuristics")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=6.8, frameon=False)

    fig.tight_layout(w_pad=1.5)
    save_both(fig, "fig3_semantic_and_behavior")


if __name__ == "__main__":
    make_fig1_pipeline_status()
    make_fig2_representation_shift()
    make_fig3_semantic_and_behavior()
    print("Generated all Project 2 B&W figures successfully.")
