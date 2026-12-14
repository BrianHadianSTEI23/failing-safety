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
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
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


def _gradient_node(ax, cx, cy, w, h, c_top, c_bot, title, rep, edge="#3A404A", ls="-", lw=1.0, radius=0.18):
    """Draw a compact matte rounded node with an intuitive vertical color gradient."""
    from matplotlib.colors import LinearSegmentedColormap
    patch = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor="none", edgecolor=edge, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(patch)
    grad = np.linspace(0, 1, 128).reshape(128, 1)
    cmap = LinearSegmentedColormap.from_list("node_grad", [c_top, c_bot])
    im = ax.imshow(
        grad, aspect="auto", cmap=cmap, origin="upper",
        extent=[cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2], zorder=3
    )
    im.set_clip_path(patch)
    ax.text(cx, cy + h * 0.17, title, fontsize=7.5, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(cx, cy - h * 0.20, rep, fontsize=6.7, color="#3F4752", ha="center", va="center", zorder=5)


def _edge(ax, p1, p2, label="", rad=0.0, lx=0.0, ly=0.0, ls="-", ha="center"):
    """Draw a neutral uncolored (charcoal) straight or gently curved arrow with function label."""
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(
            arrowstyle="-|>", lw=1.05, color="#3A404A", linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2
        ),
        zorder=2
    )
    if label:
        mx = (p1[0] + p2[0]) / 2 + lx
        my = (p1[1] + p2[1]) / 2 + ly
        ax.text(
            mx, my, label, fontsize=6.3, color="#4A525E", ha=ha, va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0, alpha=0.88), zorder=6
        )


def make_fig1_pipeline_status() -> None:
    """Expanded node-and-function-arrow architecture for Failing Safety with horizontal dotted level dividers."""
    fig, ax = plt.subplots(figsize=(9.2, 4.75))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    levels = [
        (4.82, "BASE &\nSHIFTS"),
        (3.52, "RESIDUAL &\nTRANSFORM"),
        (2.12, "EVAL &\nAUDITS"),
        (0.75, "OBJECTIVES\n& GATES"),
    ]
    for y_sep in (4.18, 2.84, 1.44):
        ax.axhline(y_sep, xmin=0.01, xmax=0.99, color="#B6BFC9", ls=":", lw=1.0, zorder=1)
    for y_lbl, txt in levels:
        ax.text(0.10, y_lbl, txt, fontsize=6.7, fontweight="bold", color="#68727E", ha="left", va="center")

    # Level 1: Base ID -> Shifted OOD
    _gradient_node(ax, 3.25, 4.82, 2.35, 0.72, "#EEF4F8", "#C8DCEB",
                   "Base English (ID)", r"$x_{\mathrm{ID}}$: 8 scen. $\times$ 4 states = 32")
    _gradient_node(ax, 7.65, 4.82, 2.80, 0.72, "#DCE8F2", "#E8C9BC",
                   "Shifted Variants (OOD)", r"$x_{\mathrm{OOD}}$: 252 elig. + 4 inelig.")
    _edge(ax, (4.45, 4.82), (6.22, 4.82), "3 shift families\n(Ling., Ctx., Sem./Lex.)", rad=0.0, ly=0.18)

    # Level 2: Representations & Direction Decomposition
    _gradient_node(ax, 3.15, 3.52, 2.50, 0.78, "#EAF2F7", "#C2D8E8",
                   "Residual Extraction", r"$h_{21}(x) \in \mathbb{R}^{896}$ (ID & OOD)")
    _gradient_node(ax, 8.65, 3.52, 2.55, 0.78, "#D4E3EE", "#E6BFA9",
                   "Indonesian LoRA Shift", r"$\Delta h = \Delta h_\parallel + \Delta h_\perp$ (7 scen.)")

    _edge(ax, (3.15, 4.44), (3.15, 3.92), "prefill\n(rep_pen = 1.0)", rad=0.0, lx=-0.65)
    _edge(ax, (6.45, 4.46), (4.05, 3.92), "OOD prefill", rad=0.08, lx=-0.12, ly=0.08)
    _edge(ax, (8.45, 4.44), (8.65, 3.92), "AEGIS 8-scen. fitter\n+ C_lora diff", rad=0.0, lx=0.72)

    # Level 3: Evaluation & Audit Nodes
    _gradient_node(ax, 2.20, 2.12, 2.00, 0.78, "#EEF5F0", "#CBE0D2",
                   "ID→OOD Probe", r"$\hat{y}_{\mathrm{OOD}}$ vs. TF-IDF")
    _gradient_node(ax, 4.55, 2.12, 1.95, 0.78, "#F3F5F7", "#DCE1E6",
                   "Behavioral Pilot", r"$Y_{63} \in \mathcal{T}_7$ (blinded)")
    _gradient_node(ax, 6.85, 2.12, 1.95, 0.78, "#FBF5EA", "#ECD8B4",
                   "Semantic Audit", r"55 pairs (35/16/4)")
    _gradient_node(ax, 9.30, 2.12, 2.00, 0.78, "#FBF0EC", "#E8C2B3",
                   "L21 Writes (Indon.)", r"C, E, D, G, I ($r_\perp$)")

    _edge(ax, (2.70, 3.12), (2.25, 2.52), "4-fold GroupKFold", rad=0.08, lx=-0.52)
    _edge(ax, (3.70, 3.12), (4.45, 2.52), "greedy decode\n(2 scen.)", rad=-0.08, lx=0.45)
    _edge(ax, (6.50, 4.44), (6.50, 2.52), "human\nsem./auth.", rad=0.0, lx=-0.52, ly=-0.02)
    _edge(ax, (8.85, 3.12), (9.25, 2.52), "prefill hook\n(L21 / L18)", rad=-0.08, lx=0.48)

    # Level 4: Objectives & Confirmatory Gates
    _gradient_node(ax, 2.45, 0.72, 2.35, 0.80, "#EEF5F0", "#CBE0D2",
                   "Representation H2", r"Binary vs. 4-way transfer")
    _gradient_node(ax, 5.45, 0.72, 2.50, 0.80, "#FBF5EA", "#E6D7BC",
                   "Validity & Behavior", r"Drift filter + 63 QA")
    _gradient_node(ax, 8.85, 0.72, 2.85, 0.80, "#FBF0EC", "#E5B9A7",
                   "Causal Gap (Blocked)", r"$\Delta_{\mathrm{causal}}, G_{\mathrm{causal}}$ (2/7 audited)", ls="--")

    _edge(ax, (2.20, 1.72), (2.40, 1.13), "OOF AUROC /\nBalAcc", rad=0.0, lx=-0.52)
    _edge(ax, (4.60, 1.72), (5.05, 1.13), "7-label QA", rad=0.08, lx=-0.42)
    _edge(ax, (6.60, 1.72), (5.85, 1.13), "exclude\nctx drift", rad=-0.06, lx=-0.12)
    _edge(ax, (7.20, 1.72), (8.15, 1.13), "10-pair blinded\nsem. gate", rad=0.06, lx=0.16, ls="--")
    _edge(ax, (9.30, 1.72), (9.05, 1.13), "clustered\nbootstrap", rad=-0.08, lx=0.48)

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
