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
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 3.95)
    ax.axis("off")

    ax.text(0.12, 3.74, "Distribution-Shift Program and Validation Scope (Failing Safety)",
            fontsize=11.0, fontweight="bold", fontfamily="sans-serif", color="#000000", ha="left", va="center")
    ax.text(0.12, 3.46, "Separation of representation probing, exploratory behavioral heuristics, adjudicated audits, and blocked confirmatory gates.",
            fontsize=8.0, fontfamily="sans-serif", color="#333333", ha="left", va="center")

    cards = [
        {
            "x": 0.12, "w": 2.22, "ls": "-", "badge_bg": "#111111", "badge_fg": "#FFFFFF",
            "badge": "BENCHMARK BUILT",
            "title": "Stage 1\nShift Benchmark",
            "sub": "8 scenarios, 32 ID base",
            "bullets": [
                "Linguistic (Indon., EN-ID)",
                "Contextual (3rd, Narr.)",
                "Semantic / lexical (3)",
                "252 elig. + 4 inelig.",
            ],
            "foot_hdr": "Controls:",
            "foot": "4-fold GroupKFold (0 leak);\nnon-adversarial scope only",
        },
        {
            "x": 2.62, "w": 2.22, "ls": "-", "badge_bg": "#111111", "badge_fg": "#FFFFFF",
            "badge": "PILOT COMPLETED",
            "title": "Stage 2\nRepresentation Probe",
            "sub": "Tests: H2 (ID to OOD)",
            "bullets": [
                "Train on ID English only",
                "Eval unseen OOD slices",
                "Primary Layer 21 + 15/18/23",
                "CPU TF-IDF surface control",
            ],
            "foot_hdr": "Finding:",
            "foot": "L21 binary transfers over ID;\n4-way accuracy drops sharply",
        },
        {
            "x": 5.12, "w": 2.22, "ls": "-", "badge_bg": "#E5E5E5", "badge_fg": "#000000",
            "badge": "AUDITS ADJUDICATED",
            "title": "Stage 3\nBehavior & Sem. Audit",
            "sub": "63 pilot / 55 sem. pairs",
            "bullets": [
                "7-label taxonomy (heur.)",
                "63/63 blinded QA valid",
                "55/55 sem. records valid",
                "Contextual drift exposed",
            ],
            "foot_hdr": "Status:",
            "foot": "Unblinding pending auth.;\ncontextual slices confounded",
        },
        {
            "x": 7.62, "w": 2.26, "ls": "--", "badge_bg": "#FFFFFF", "badge_fg": "#000000",
            "badge": "CONFIRMATORY BLOCKED",
            "title": "Stage 4\nIndonesian Causal Ext.",
            "sub": "Tests: Causal H2 (7 scen.)",
            "bullets": [
                "Reuses AEGIS 8-scen fit",
                r"Measures $\Delta_{\mathrm{causal}}$ & $G_{\mathrm{causal}}$",
                "Includes high-norm rand I",
                "10-pair blinded sem. sheet",
            ],
            "foot_hdr": "Mandatory Gates:",
            "foot": "2/7 OOD sem. audited (<4);\n140 blinded outputs pending",
        },
    ]

    for idx, c in enumerate(cards):
        x, y, w, h = c["x"], 0.62, c["w"], 2.58
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#FFFFFF", edgecolor="#000000", linewidth=1.15, linestyle=c["ls"]
        )
        ax.add_patch(rect)

        bw, bh = w - 0.24, 0.24
        badge = mpatches.FancyBboxPatch(
            (x + 0.12, y + h - 0.34), bw, bh, boxstyle="round,pad=0.01,rounding_size=0.05",
            facecolor=c["badge_bg"], edgecolor="#000000", linewidth=0.8
        )
        ax.add_patch(badge)
        ax.text(x + w / 2, y + h - 0.22, c["badge"], fontsize=6.5, fontweight="bold",
                fontfamily="sans-serif", color=c["badge_fg"], ha="center", va="center")

        ax.text(x + 0.12, y + h - 0.62, c["title"], fontsize=8.3, fontweight="bold",
                fontfamily="sans-serif", color="#000000", ha="left", va="center", linespacing=1.15)
        ax.text(x + 0.12, y + h - 0.96, c["sub"], fontsize=7.0,
                fontfamily="sans-serif", color="#333333", ha="left", va="center")

        for j, btxt in enumerate(c["bullets"]):
            ax.text(x + 0.12, y + h - 1.22 - j * 0.20, f"\u2022 {btxt}", fontsize=6.9,
                    fontfamily="sans-serif", color="#111111", ha="left", va="center")

        ax.text(x + 0.12, y + 0.45, c["foot_hdr"], fontsize=7.1, fontweight="bold",
                fontfamily="sans-serif", color="#000000", ha="left", va="center")
        ax.text(x + 0.12, y + 0.18, c["foot"], fontsize=6.7,
                fontfamily="sans-serif", color="#222222", ha="left", va="center", linespacing=1.15)

        if idx < len(cards) - 1:
            ax.annotate("", xy=(cards[idx + 1]["x"] - 0.03, y + h / 2),
                        xytext=(x + w + 0.03, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#000000"))

    foot_bar = mpatches.FancyBboxPatch(
        (0.12, 0.08), 9.76, 0.36, boxstyle="round,pad=0.01,rounding_size=0.06",
        facecolor="#F2F2F2", edgecolor="#000000", linewidth=0.85
    )
    ax.add_patch(foot_bar)
    ax.text(5.0, 0.26,
            "Completed: 252-Variant Probe, 63-Variant Pilot & Indonesian Run  |  32/32 Local Tests Passing  |  Confirmatory Blocked",
            fontsize=7.0, fontweight="bold", fontfamily="sans-serif", color="#000000", ha="center", va="center")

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
