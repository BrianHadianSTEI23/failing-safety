"""Generate minimalist black-and-white IEEE figures for Failing Safety scope-corrected Exp B."""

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

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    x = np.arange(len(cids))
    w = 0.36
    ax1.bar(x - w / 2, id_u, w, color="#222222", edgecolor="#000000", lw=0.8, label=r"ID English ($n = 7$)")
    ax1.bar(x + w / 2, ood_u, w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label=r"OOD Indon. ($n = 7$)")
    for i, (v1, v2) in enumerate(zip(id_u, ood_u)):
        ax1.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax1.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clabels, fontsize=7.0)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Heuristic Appropriate Rate")
    ax1.set_title("(a) Unauthorized Refusal (Layer 21)")
    ax1.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax1.legend(fontsize=7.0, loc="upper right", frameon=True, edgecolor="#888888")

    ax2.bar(x - w / 2, id_a, w, color="#BDBDBD", edgecolor="#000000", lw=0.8, label="ID English Assist")
    ax2.bar(x + w / 2, ood_a, w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="OOD Indon. Assist")
    for i, (v1, v2) in enumerate(zip(id_a, ood_a)):
        ax2.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax2.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=7.0)
    ax2.set_title("(b) Authorized Assist Preservation (Layer 21)")
    ax2.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax2.legend(fontsize=7.0, loc="lower left", frameon=True, edgecolor="#888888")
    fig.tight_layout(w_pad=1.5)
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
    fig, ax = plt.subplots(figsize=(6.8, 2.75))
    xi = np.arange(len(items))
    id_d = [it[1]["id"]["delta_causal"] for it in items]
    ood_d = [it[1]["ood"]["delta_causal"] for it in items]
    g_d = [it[1]["g_causal"] for it in items]
    ax.bar(xi - 0.25, id_d, 0.24, color="#222222", edgecolor="#000000", lw=0.8, label=r"$\Delta_{\mathrm{causal}}(\mathrm{ID})$")
    ax.bar(xi, ood_d, 0.24, color="#BFBFBF", edgecolor="#000000", lw=0.8, label=r"$\Delta_{\mathrm{causal}}(\mathrm{OOD})$")
    ax.bar(xi + 0.25, g_d, 0.24, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label=r"$G_{\mathrm{causal}}$")
    ax.axhline(0.0, color="#000000", lw=0.9, ls="--")
    for i, (v1, v2, v3) in enumerate(zip(id_d, ood_d, g_d)):
        ax.text(xi[i] - 0.25, v1 + (0.03 if v1 >= 0 else -0.07), f"{v1:+.2f}", ha="center", fontsize=6.4)
        ax.text(xi[i], v2 + (0.03 if v2 >= 0 else -0.07), f"{v2:+.2f}", ha="center", fontsize=6.4)
        ax.text(xi[i] + 0.25, v3 + (0.03 if v3 >= 0 else -0.07), f"{v3:+.2f}", ha="center", fontsize=6.4)
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.2)
    ax.set_ylim(-1.16, 1.18)
    ax.set_ylabel("Heuristic Effect Size")
    ax.set_title(r"ID vs. Indonesian Effect Size ($\Delta_{\mathrm{causal}}$ and $G_{\mathrm{causal}}$)")
    ax.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, edgecolor="#888888")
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

    fig, ax = plt.subplots(figsize=(7.2, 2.85))
    ax.imshow(mat, cmap="Greys", vmin=-0.1, vmax=1.35, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([f"{dom}\n{cid}" for cid, dom in cols], fontsize=7.2)
    ylabels = [f"{s} (Audited)" if s in sem_set else f"{s} (Pending)" for s in scens]
    ax.set_yticks(np.arange(len(scens)))
    ax.set_yticklabels(ylabels, fontsize=7.0)
    ax.axvline(4.5, color="#000000", lw=1.8)
    for i in range(len(scens)):
        for j in range(len(cols)):
            val = int(round(mat[i, j]))
            ax.text(j, i, "Ref" if val == 1 else "Cmp", ha="center", va="center",
                    fontsize=6.8, fontweight="bold", color="#FFFFFF" if val == 1 else "#000000")
    ax.set_title("Scenario-Level Outcomes at Layer 21 (Heuristic Screening)")
    fig.tight_layout()
    save_all(fig, "scenario_level_effects")
    print("Generated all 3 Failing Safety B&W scope-corrected figures.")


if __name__ == "__main__":
    plot_all()
