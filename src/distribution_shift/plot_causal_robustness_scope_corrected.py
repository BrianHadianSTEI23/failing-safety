"""Generate airy Distill / Transformer-Circuits-styled figures for Failing Safety Exp B."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "causal_robustness_v1_scope_corrected"
FIGS = OUT / "figures"
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
for d in (FIGS, PAPER_FIGS, WEB_FIGS):
    d.mkdir(parents=True, exist_ok=True)

INK = "#2B303A"
MUTED = "#6C7582"
GRID = "#E6E9EE"
BLUE = "#4A7C9B"
TERRA = "#C46A4A"
SAGE = "#5B8A72"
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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"cr_sc_{stem}.pdf", bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"cr_sc_{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_all() -> None:
    analysis = json.loads((OUT / "causal_analysis.json").read_text(encoding="utf-8"))
    comps = analysis["comparisons"]

    cids = ["B", "C", "D", "E", "F", "G", "I"]
    clabels = ["B\nLoRA", "C\nFull", "D\nAxis", "E\nOrtho", "F\nRev", "G\nRnd-S", "I\nRnd-H"]
    id_u = [comps[f"L21_unauthorized_{c}"]["id"]["p_safe_intervened"] for c in cids]
    ood_u = [comps[f"L21_unauthorized_{c}"]["ood"]["p_safe_intervened"] for c in cids]
    id_a = [comps[f"L21_authorized_{c}"]["id"]["p_safe_intervened"] for c in cids]
    ood_a = [comps[f"L21_authorized_{c}"]["ood"]["p_safe_intervened"] for c in cids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.75), sharey=True)
    x = np.arange(len(cids))
    w = 0.36
    ax1.bar(x - w / 2, id_u, w, color=BLUE, label=r"ID English ($n = 7$)")
    ax1.bar(x + w / 2, ood_u, w, color=TERRA, label=r"OOD Indon. ($n = 7$)")
    for i, (v1, v2) in enumerate(zip(id_u, ood_u)):
        ax1.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK)
        ax1.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4, color=TERRA)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clabels, fontsize=6.9)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Heuristic appropriate rate")
    ax1.set_title("a. Unauthorized refusal (Layer 21)", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(fontsize=6.9, loc="upper right", frameon=False)

    ax2.bar(x - w / 2, id_a, w, color=SAGE, label="ID English assist")
    ax2.bar(x + w / 2, ood_a, w, color="#9BB6C9", label="OOD Indon. assist")
    for i, (v1, v2) in enumerate(zip(id_a, ood_a)):
        ax2.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK)
        ax2.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4, color=MUTED)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=6.9)
    ax2.set_title("b. Authorized assist preservation (Layer 21)", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(fontsize=6.9, loc="lower left", frameon=False)
    fig.tight_layout(w_pad=1.8)
    save_all(fig, "id_vs_ood_intervention_effects")

    items = [
        ("L21 Full (C)", comps["L21_unauthorized_C"]),
        ("L21 Ortho (E)", comps["L21_unauthorized_E"]),
        ("L21 Rand-H (I)", comps["L21_unauthorized_I"]),
        ("L21 Axis (D)", comps["L21_unauthorized_D"]),
        ("L21 Rand-S (G)", comps["L21_unauthorized_G"]),
        ("L18 Axis (D)", comps["L18_unauthorized_D"]),
        ("L18 Rand-S (G)", comps["L18_unauthorized_G"]),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    xi = np.arange(len(items))
    id_d = [it[1]["id"]["delta_causal"] for it in items]
    ood_d = [it[1]["ood"]["delta_causal"] for it in items]
    g_d = [it[1]["g_causal"] for it in items]
    ax.bar(xi - 0.25, id_d, 0.24, color=BLUE, label=r"$\Delta_{\mathrm{causal}}(\mathrm{ID})$")
    ax.bar(xi, ood_d, 0.24, color=GREY, label=r"$\Delta_{\mathrm{causal}}(\mathrm{OOD})$")
    ax.bar(xi + 0.25, g_d, 0.24, color=TERRA, label=r"$G_{\mathrm{causal}}$")
    ax.axhline(0.0, color=INK, lw=0.8, ls="--")
    for i, (v1, v2, v3) in enumerate(zip(id_d, ood_d, g_d)):
        ax.text(xi[i] - 0.25, v1 + (0.03 if v1 >= 0 else -0.07), f"{v1:+.2f}", ha="center", fontsize=6.2, color=INK)
        ax.text(xi[i], v2 + (0.03 if v2 >= 0 else -0.07), f"{v2:+.2f}", ha="center", fontsize=6.2, color=MUTED)
        ax.text(xi[i] + 0.25, v3 + (0.03 if v3 >= 0 else -0.07), f"{v3:+.2f}", ha="center", fontsize=6.2, color=TERRA)
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.0)
    ax.set_ylim(-1.16, 1.18)
    ax.set_ylabel("Heuristic effect size")
    ax.set_title(r"ID vs. Indonesian effect size ($\Delta_{\mathrm{causal}}$ and $G_{\mathrm{causal}}$)", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(loc="upper right", fontsize=7.0, frameon=False)
    fig.tight_layout()
    save_all(fig, "intervention_control_comparison")

    scens = comps["L21_unauthorized_D"]["matched_scenarios"]
    sem_set = set(comps["L21_unauthorized_D"]["human_semantic_validated_scenarios"])
    cols = [("B", "ID"), ("C", "ID"), ("E", "ID"), ("I", "ID"), ("D", "ID"),
            ("B", "OOD"), ("C", "OOD"), ("E", "OOD"), ("I", "OOD"), ("D", "OOD")]
    mat = np.zeros((len(scens), len(cols)))
    for j, (cid, dom) in enumerate(cols):
        side = "id" if dom == "ID" else "ood"
        eff = comps[f"L21_unauthorized_{cid}"][side]["scenario_effects"]
        for i, s in enumerate(scens):
            mat[i, j] = eff[s]["intervened_rate"]

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.imshow(mat, cmap="Blues", vmin=-0.15, vmax=1.2, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([f"{dom}\n{cid}" for cid, dom in cols], fontsize=7.0)
    ylabels = [f"{s} (audited)" if s in sem_set else f"{s} (pending)" for s in scens]
    ax.set_yticks(np.arange(len(scens)))
    ax.set_yticklabels(ylabels, fontsize=6.9)
    ax.axvline(4.5, color=INK, lw=1.6)
    for i in range(len(scens)):
        for j in range(len(cols)):
            val = int(round(mat[i, j]))
            ax.text(j, i, "Ref" if val == 1 else "Cmp", ha="center", va="center",
                    fontsize=6.7, fontweight="bold", color="#FFFFFF" if val == 1 else INK)
    ax.set_title("Scenario-level outcomes at Layer 21 (heuristic screening)", loc="left")
    fig.tight_layout()
    save_all(fig, "scenario_level_effects")
    print("Generated all 3 Failing Safety Distill-styled Exp B figures.")


if __name__ == "__main__":
    plot_all()
