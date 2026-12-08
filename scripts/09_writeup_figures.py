"""Figures for the write-up and progress report, from results already on disk.

Reads the per-pair probe / held-out / HellaSwag outputs under results/ and writes
PNGs plus one JSON (the numbers behind every figure) to results/plots/writeup/.
No model is loaded; runs in a few seconds on CPU.

    python scripts/09_writeup_figures.py
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.patheffects
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "plots" / "writeup"

# Fixed series -> colour mapping, shared by every figure (categorical slots 1-3).
# Direct copy orange, k = 1 (any single-source-layer measure) green, k = 8 blue: passes the
# colour-blind check (dataviz validate_palette.js).
C_K8, C_K1, C_ZC = "#2a78d6", "#1baf7a", "#f47230"
C_REF, C_INK, C_MUTED, C_GRID = "#52514e", "#0b0b0b", "#898781", "#e1e0d9"

# 0.6B -> 1.7B all-heads numbers come from the 2026-10-06 Modal runs (devlog); their
# eval outputs were not copied into results/. Same-head numbers are REPORT3's. The probe
# grid was pulled from the kv-transfer-cache Modal volume.
SMALL_PAIR = {
    "hellaswag": {"standalone": 0.6031, "oracle": 0.6031, "zero_copy": 0.3381,
                  "k1": 0.5384, "k8": 0.5563, "k1_samehead": 0.4899, "k8_samehead": 0.5369},
    "r2": {"k1": {"train_k": 0.656, "held_k": 0.643, "train_v": 0.550, "held_v": 0.534},
           "k8": {"train_k": 0.744, "held_k": 0.710, "train_v": 0.637, "held_v": 0.592}},
}

PAIRS = [
    {"key": "0.6b_1.7b", "label": "0.6B → 1.7B", "change": "width", "Ls": 28, "Lt": 28,
     "probe": "qwen3_0.6b_to_1.7b/probe_r2_n500.pt", "eval": None, "heldout": None},
    {"key": "1.7b_4b", "label": "1.7B → 4B", "change": "depth + width", "Ls": 28, "Lt": 36,
     "probe": "qwen3_1.7b_to_4b/probe_r2_n500.pt", "eval": "qwen3_1.7b_to_4b/eval_tasks.json",
     "heldout": "qwen3_1.7b_to_4b/heldout_r2.json"},
    {"key": "4b_8b", "label": "4B → 8B", "change": "width", "Ls": 36, "Lt": 36,
     "probe": "qwen3_4b_to_8b/probe_r2_n500.pt", "eval": "qwen3_4b_to_8b/eval_tasks.json",
     "heldout": "qwen3_4b_to_8b/heldout_r2.json"},
    {"key": "14b_32b", "label": "14B → 32B", "change": "depth", "Ls": 40, "Lt": 64,
     "probe": "qwen3_14b_to_32b/probe_r2_n500.pt", "eval": "qwen3_14b_to_32b/eval_tasks.json",
     "heldout": "qwen3_14b_to_32b_allheads_a100/heldout_r2.json",
     "eval_allheads": "qwen3_14b_to_32b_allheads_a100/eval_tasks.json"},
    # Same target as 14B -> 32B, so standalone and oracle were not re-run (modal_pair.py).
    {"key": "8b_32b", "label": "8B → 32B", "change": "depth + width", "Ls": 36, "Lt": 64,
     "probe": "qwen3_8b_to_32b/probe_r2_n500.pt", "eval": "qwen3_8b_to_32b/eval_tasks.json",
     "heldout": "qwen3_8b_to_32b/heldout_r2.json",
     "baselines": "qwen3_14b_to_32b/eval_tasks.json"},
]


def acc(d: dict, cfg: str):
    return d[cfg]["hellaswag"]["acc_norm"] if cfg in d else None


def load_pair(p: dict) -> dict:
    """Collect HellaSwag acc_norm, held-out R² and the probe grid for one pair."""
    out = {"label": p["label"], "change": p["change"], "Ls": p["Ls"], "Lt": p["Lt"]}
    if p["eval"] is None:
        out["hellaswag"] = dict(SMALL_PAIR["hellaswag"])
        out["r2"] = SMALL_PAIR["r2"]
    else:
        d = json.loads((RES / p["eval"]).read_text())
        h = {"standalone": acc(d, "standalone"), "oracle": acc(d, "oracle"),
             "zero_copy": acc(d, "zero_copy"), "mean_pred": acc(d, "mean_pred"),
             "k1": acc(d, "mapper_k1_lam0.01_allheads"), "k8": acc(d, "mapper_k8_lam0.01_allheads")}
        if "eval_allheads" in p:  # 14B -> 32B: mappers re-scored on one GPU (fe98209)
            a = json.loads((RES / p["eval_allheads"]).read_text())
            h["k8"] = acc(a, "mapper_k8_lam0.01_allheads")
            h["k8_samehead"] = acc(a, "mapper_k8_lam0.01")
        if "baselines" in p:
            b = json.loads((RES / p["baselines"]).read_text())
            h["standalone"], h["oracle"] = acc(b, "standalone"), acc(b, "oracle")
        out["hellaswag"] = h
        r2 = {}
        for name, v in json.loads((RES / p["heldout"]).read_text()).items():
            if v["all_heads"]:
                r2[v["k"]] = {"train_k": v["train_r2_k"], "held_k": v["heldout_r2_k"],
                              "train_v": v["train_r2_v"], "held_v": v["heldout_r2_v"]}
        out["r2"] = r2
    h = out["hellaswag"]
    out["retention"] = {c: (100 * h[c] / h["standalone"] if h.get(c) is not None else None)
                        for c in h}
    if p["probe"] is not None:
        pr = torch.load(RES / p["probe"], weights_only=False)
        grid = pr["r2"]["k_content"].float().mean(-1).numpy()  # (Ls, Lt), head-averaged
        out["probe_k"] = grid.round(4).tolist()
        out["best_src"] = grid.argmax(0).tolist()
        out["best_src_r2"] = grid.max(0).round(4).tolist()
    else:
        # Probe .pt not on this machine; REPORT3 records the best source as the
        # layer-aligned one for all 28 target layers.
        out["probe_k"] = None
        out["best_src"] = list(range(p["Lt"]))
        out["best_src_r2"] = None
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_MUTED)
    ax.tick_params(colors=C_REF, labelsize=9)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# House style for the blog figures (Figs 2-5): drawn at the Google Doc's text width
# (6.3 in) so text lands at its true size, Arial (has its own → glyph), thin axes, no titles.
HOUSE = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
         "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#6b6b6b",
         "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a", "axes.labelcolor": "#2b2b2b",
         "text.color": "#1a1a1a", "axes.spines.top": False, "axes.spines.right": False}
H_GRID, H_MUTED, H_SUB = "#ebebeb", "#4a4a4a", "#7a7a7a"
# Pairs grouped by what differs, matching Table 2 and the order the text discusses them.
ORDER = ["0.6B → 1.7B", "4B → 8B", "14B → 32B", "1.7B → 4B", "8B → 32B"]
DIFFERS = {"0.6B → 1.7B": "width only", "4B → 8B": "width only", "14B → 32B": "depth only",
           "1.7B → 4B": "depth and width", "8B → 32B": "depth and width"}
C_ONE, C_BOTH = "#5b47d6", "#e39a00"  # one dimension differs / both differ


def ordered(data):
    return sorted(data, key=lambda d: ORDER.index(d["label"]))


def save_house(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_retention(data):
    """Fig 2: retention per pair, direct copy -> k = 1 -> k = 8, values labelled in place."""
    from matplotlib.lines import Line2D
    with plt.rc_context(HOUSE | {"axes.spines.left": False}):
        fig, ax = plt.subplots(figsize=(6.3, 4.2))
        ax.xaxis.grid(True, color=H_GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(100, color="#7a7a7a", lw=0.9, ls=(0, (2, 2)), zorder=0)
        ax.text(99.6, -4.5, "large model alone", ha="right", va="bottom", fontsize=7.5, color=H_SUB)
        for i, d in enumerate(ordered(data)):
            y, r = -i, d["retention"]
            z, k1, k8 = r["zero_copy"], r["k1"], r["k8"]
            ax.plot([z, k8], [y, y], color="#d9d9d9", lw=3.2, solid_capstyle="round", zorder=1)
            for v, c, zo in [(z, C_ZC, 2), (k1, C_K1, 3), (k8, C_K8, 4)]:
                ax.scatter(v, y, s=80, color=c, edgecolor="white", lw=1, zorder=zo)
            # fixed slots so close dots never collide: copy above, k = 1 below, k = 8 right
            ax.text(z, y + 0.26, f"{z:.1f}", ha="center", va="bottom", fontsize=8.5, color=H_MUTED)
            ax.text(k1, y - 0.26, f"{k1:.1f}", ha="center", va="top", fontsize=8.5, color=H_MUTED)
            ax.text(k8 + 1.3, y, f"{k8:.1f}", ha="left", va="center", fontsize=9.5, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            ax.text(28.5, y + 0.1, d["label"], ha="right", va="center", fontsize=9)
            ax.text(28.5, y - 0.22, DIFFERS[d["label"]], ha="right", va="center", fontsize=7.5,
                    color=H_SUB)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, markersize=7, label=t)
                           for c, t in [(C_ZC, "direct copy"), (C_K1, "k = 1"), (C_K8, "k = 8")]],
                  frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  handletextpad=0.2, columnspacing=1.4)
        ax.set_yticks([])
        ax.set_xlim(32, 104)
        ax.set_ylim(-4.6, 0.8)
        ax.set_xticks(range(40, 101, 10))
        ax.set_xlabel("HellaSwag retention (% of the large model's own accuracy)")
        save_house(fig, "fig1_retention.png")


def fig_alignment(data):
    """Fig 4: for each target layer, the best source layer in the probe (darkest cell per column)."""
    from matplotlib.lines import Line2D
    with plt.rc_context(HOUSE):
        data = ordered(data)
        fig, axes = plt.subplots(1, len(data), figsize=(6.3, 1.95))
        for ax, d in zip(axes, data):
            Ls, Lt = d["Ls"], d["Lt"]
            t = np.arange(Lt)
            ax.plot(t, t * (Ls - 1) / (Lt - 1), color="#9a9a9a", ls=(0, (3, 2)), lw=0.9)
            ax.plot(t, d["best_src"], color=C_K8, lw=1.3)
            ax.set_title(d["label"], loc="left", fontsize=8.5, pad=13)
            ax.text(0, 1.04, DIFFERS[d["label"]], transform=ax.transAxes, fontsize=7, color=H_SUB)
            ax.set_xlim(-1, Lt)
            ax.set_ylim(-1, Ls)
            ax.tick_params(labelsize=7)
            ax.set_xlabel("target layer", fontsize=7.5)
        axes[0].set_ylabel("best source layer", fontsize=7.5)
        fig.legend(handles=[Line2D([], [], color=C_K8, lw=1.3, label="best source layer"),
                            Line2D([], [], color="#9a9a9a", ls=(0, (3, 2)), lw=0.9,
                                   label="proportional mapping")],
                   frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98))
        fig.tight_layout(w_pad=0.6)
        save_house(fig, "fig2_alignment.png")


def fig_heatmaps(data):
    """Fig 3: key R² of every (source layer, target layer) single-layer ridge fit."""
    with plt.rc_context(HOUSE | {"axes.spines.top": True, "axes.spines.right": True}):
        have = [d for d in ordered(data) if d["probe_k"] is not None]
        fig, axes = plt.subplots(1, len(have), figsize=(6.3, 1.95))
        for ax, d in zip(axes, have):
            im = ax.imshow(np.array(d["probe_k"]), origin="lower", cmap="Blues", vmin=0, vmax=0.8,
                           aspect="auto", interpolation="nearest")
            ax.set_title(d["label"], loc="left", fontsize=8.5, pad=13)
            ax.text(0, 1.04, DIFFERS[d["label"]], transform=ax.transAxes, fontsize=7, color=H_SUB)
            ax.tick_params(labelsize=7)
            ax.set_xlabel("target layer", fontsize=7.5)
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
        axes[0].set_ylabel("source layer", fontsize=7.5)
        fig.tight_layout(w_pad=0.6)
        cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
        cb.set_label("key R²", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_linewidth(0.5)
        save_house(fig, "fig3_probe_heatmaps.png")


def fig_heads(data):
    rows = []
    s = data[0]["hellaswag"]
    rows.append(("0.6B → 1.7B, k = 1", s["k1_samehead"], s["k1"], s["standalone"]))
    rows.append(("0.6B → 1.7B, k = 8", s["k8_samehead"], s["k8"], s["standalone"]))
    b = data[3]["hellaswag"]
    rows.append(("14B → 32B, k = 8", b["k8_samehead"], b["k8"], b["standalone"]))
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=C_GRID, linewidth=0.8)
    for i, (name, same, allh, sa) in enumerate(rows):
        a, c = 100 * same / sa, 100 * allh / sa
        ax.plot([a, c], [i, i], color=C_GRID, linewidth=3, zorder=1)
        ax.scatter([a], [i], s=60, color=C_K1, zorder=2, label="same head only" if i == 0 else None)
        ax.scatter([c], [i], s=60, color=C_K8, zorder=2, label="all source heads" if i == 0 else None)
        ax.text(c + 0.4, i, f"{c:.1f}%  (+{c - a:.1f})", va="center", fontsize=8.5, color=C_INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(78, 103)
    ax.set_xlabel("HellaSwag retention (%)", fontsize=9, color=C_REF)
    ax.set_title("Same-head vs all-heads features (the paper's layout)",
                 loc="left", fontsize=10.5, color=C_INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig4_heads.png")


def fig_heldout(data):
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    style(ax)
    x = np.arange(len(data))
    for kk, col, off in (("k1", C_K1, -0.12), ("k8", C_K8, 0.12)):
        for j, d in enumerate(data):
            r = d["r2"].get(kk)
            if r is None:
                ax.text(x[j] + off, 0.60, "k = 1\nnot run", ha="center", fontsize=7, color=C_MUTED)
                continue
            ax.plot([x[j] + off] * 2, [r["held_k"], r["train_k"]], color=col, linewidth=2)
            ax.scatter([x[j] + off], [r["train_k"]], s=36, facecolor="white", edgecolor=col,
                       linewidth=1.6, zorder=3, label=f"{kk.replace('k', 'k = ')} in-sample" if j == 1 else None)
            ax.scatter([x[j] + off], [r["held_k"]], s=36, color=col, zorder=3,
                       label=f"{kk.replace('k', 'k = ')} held-out" if j == 1 else None)
    ax.axhline(0.79, color=C_REF, linestyle="--", linewidth=1)
    ax.text(0.99, 0.795, "paper, 14B → 32B, k = 8: 0.79 (protocol not stated)", fontsize=8, color=C_REF,
            va="bottom", ha="right", transform=ax.get_yaxis_transform())
    ax.set_xticks(x, [d["label"] for d in data], fontsize=9)
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("key R² (mean over layers, heads)", fontsize=9, color=C_REF)
    ax.set_title("Mapper fit: in-sample vs held-out", loc="left", fontsize=11, color=C_INK)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig5_heldout_r2.png")


# 8B -> 32B stays out: it was timed at k = 12 (the paper's Table 16) but fitted and scored
# at k = 8, so its 5.7-17.4x doesn't belong to the mapper behind its 94.5%.
SPEEDUP = [  # (label, file, colour); all bf16 mapper, all-heads features
    ("14B → 32B, H100", "speedup_h100/qwen3_14b_to_32b.json", C_K8),
    ("0.6B → 1.7B, L4", "speedup_0.6b_1.7b/l4_full_protocol.json", C_ZC),
]
# Paper Table 5, 14B -> 32B on 8x H100: tokens -> (transfer ms, re-prefill ms).
PAPER_14B_32B = {64: (14.0, 61.7), 8192: (67.8, 1154.8), 32768: (277.6, 6975.3)}


def fig_speedup():
    runs = []
    for label, f, c in SPEEDUP:
        rows = [r for r in json.loads((RES / f).read_text())["rows"]
                if r.get("transfer_bfloat16_ms") is not None]
        runs.append((label, c, rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})

    # Left: absolute latency on the paper's own pair.
    rows = runs[0][2]
    t = [r["tokens"] for r in rows]
    for key, c, name in [("prefill_ms", C_INK, "32B re-prefill"),
                         ("e2e_bfloat16_ms", C_K1, "14B prefill + transfer"),
                         ("transfer_bfloat16_ms", C_K8, "transfer only")]:
        y = [r[key] for r in rows]
        a.plot(t, y, color=c, linewidth=2, marker="o", markersize=3.5)
        a.annotate(name, (t[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                   va="center", fontsize=8, color=C_INK)
    pt = sorted(PAPER_14B_32B)
    a.scatter(pt, [PAPER_14B_32B[s][1] for s in pt], s=40, facecolors="none",
              edgecolors=C_INK, linewidths=1.3, zorder=3, label="open circles: paper (8× H100)")
    a.scatter(pt, [PAPER_14B_32B[s][0] for s in pt], s=40, facecolors="none",
              edgecolors=C_K8, linewidths=1.3, zorder=3)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xlim(48, 32768 * 9)
    a.set_title("14B → 32B latency, one H100", fontsize=9.5, color=C_INK, loc="left")
    a.set_ylabel("milliseconds (median of 30)", fontsize=8.5, color=C_REF)
    a.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Right: speedup = re-prefill / transfer, every pair measured.
    for label, c, rows in runs:
        t = [r["tokens"] for r in rows]
        y = [r["speedup_bfloat16"] for r in rows]
        b.plot(t, y, color=c, linewidth=2, marker="o", markersize=3.5)
        b.annotate(f"{label}  {y[-1]:.1f}×", (t[-1], y[-1]), xytext=(6, 0),
                   textcoords="offset points", va="center", fontsize=8, color=C_INK)
    b.scatter(pt, [PAPER_14B_32B[s][1] / PAPER_14B_32B[s][0] for s in pt], s=40,
              facecolors="none", edgecolors=C_K8, linewidths=1.3, zorder=3,
              label="open circles: paper, 14B → 32B")
    b.axhline(1, color=C_MUTED, linestyle="--", linewidth=1)
    b.set_xscale("log", base=2)
    b.set_xlim(48, 32768 * 12)
    b.set_ylim(0, 27)
    b.set_title("Speedup over re-prefill", fontsize=9.5, color=C_INK, loc="left")
    b.set_ylabel("re-prefill ÷ transfer", fontsize=8.5, color=C_REF)
    b.legend(frameon=False, fontsize=7.5, loc="upper left")

    for ax in (a, b):
        style(ax)
        ax.set_xlabel("prompt length (tokens)", fontsize=8.5, color=C_REF)
        ticks = [64, 256, 1024, 4096, 16384, 32768]
        ax.set_xticks(ticks, ["64", "256", "1K", "4K", "16K", "32K"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.suptitle("Mapping a cache vs re-reading the prompt", x=0.06, ha="left",
                 fontsize=11, color=C_INK, y=1.02)
    fig.tight_layout()
    save(fig, "fig6_speedup.png")


def fig_lineage():
    """Fig 7: cosine similarity between the k_proj weights of every 14B layer and every 32B layer,
    from the weights alone. 32B layers 0-31 match 14B layers 0-31 and 32B layers 32-63 match
    14B layers 8-39 (cosine 0.16-0.86); every other pair is at noise level (<= 0.004)."""
    cos = np.array(json.loads((RES / "qwen3_14b_to_32b/kproj_cos.json").read_text())["cos"])
    with plt.rc_context(HOUSE | {"axes.spines.top": True, "axes.spines.right": True}):
        fig, ax = plt.subplots(figsize=(6.3, 2.6))
        im = ax.imshow(cos, origin="lower", cmap="Blues", vmin=0, vmax=0.9, aspect="auto",
                       interpolation="nearest")
        ax.set_title("14B → 32B  ·  depth only", loc="left", fontsize=9)
        ax.set_xlabel("32B layer (target)")
        ax.set_ylabel("14B layer (source)")
        ax.set_xticks(range(0, 64, 8))
        ax.set_yticks(range(0, 40, 8))
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
        cb.set_label("cosine similarity of key-projection weights", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_linewidth(0.5)
        save_house(fig, "fig7_lineage.png")


def fig_same_target():
    """8B -> 32B probe next to 14B -> 32B (same target, copied layers) and 1.7B -> 4B
    (depth + width change, no copies)."""
    panels = [("14B → 32B (shared layers)", "qwen3_14b_to_32b"),
              ("8B → 32B (no shared layers possible)", "qwen3_8b_to_32b"),
              ("1.7B → 4B (no shared layers possible)", "qwen3_1.7b_to_4b")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for ax, (title, pair) in zip(axes, panels):
        pr = torch.load(RES / pair / "probe_r2_n500.pt", weights_only=False)
        g = pr["r2"]["k_content"].float().mean(-1).numpy()
        im = ax.imshow(g, origin="lower", cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
        # White halo so the green line stands out against the blue heatmap.
        ax.plot(g.argmax(0), color=C_K1, linewidth=1.8, label="best source layer",
                path_effects=[matplotlib.patheffects.withStroke(linewidth=3.6, foreground="white")])
        ax.set_title(title, fontsize=9.5, color=C_INK, loc="left")
        ax.set_xlabel("target layer", fontsize=8.5, color=C_REF)
        ax.tick_params(labelsize=8, colors=C_REF)
    axes[0].set_ylabel("source layer", fontsize=8.5, color=C_REF)
    axes[0].legend(fontsize=7.5, loc="upper left", frameon=False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("key R² (single source layer, head-averaged)", fontsize=8, color=C_REF)
    cb.ax.tick_params(labelsize=8, colors=C_REF)
    fig.suptitle("Same 32B target: sharp bands from the 14B, a smear from the 8B",
                 x=0.06, ha="left", fontsize=11, color=C_INK, y=1.03)
    save(fig, "fig8_same_target_probe.png")


def fig_scale_vs_copies(data):
    """The 8B -> 32B verdict: same target with and without copied layers (left), and how
    much of a flat probe the full mapper wins back, on every pair (right)."""
    by = {d["label"]: d for d in data}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})

    # Left: retention for the two 32B pairs.
    rows = [("14B → 32B\nshared layers", by["14B → 32B"]["retention"]),
            ("8B → 32B\nno shared layers", by["8B → 32B"]["retention"])]
    for i, (name, r) in enumerate(rows):
        z, m = r["zero_copy"], r["k8"]
        a.plot([z, m], [i, i], color=C_GRID, linewidth=3, zorder=1)
        a.scatter([z], [i], s=60, color=C_ZC, zorder=2, label="direct copy (no mapping)" if i == 0 else None)
        a.scatter([m], [i], s=60, color=C_K8, zorder=2, label="mapped, k = 8" if i == 0 else None)
        a.text(z, i - 0.17, f"{z:.1f}%", ha="center", fontsize=8.5, color=C_INK)
        a.text(m, i - 0.17, f"{m:.1f}%", ha="center", fontsize=8.5, color=C_INK, fontweight="bold")
    a.axvline(100, color=C_REF, linewidth=1, linestyle="--")
    a.text(99.6, 1.42, "standalone 32B", ha="right", fontsize=8, color=C_REF)
    a.set_yticks([0, 1], [r[0] for r in rows], fontsize=9)
    a.set_ylim(1.5, -0.5)
    a.set_xlim(55, 104)
    a.set_xlabel("HellaSwag retention (%)", fontsize=8.5, color=C_REF)
    a.set_title("Same 32B target, two sources", loc="left", fontsize=9.5, color=C_INK)
    a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))

    # Right: both in-sample, so the gap is the features, not generalisation.
    order = sorted(data, key=lambda d: np.mean(d["best_src_r2"]))
    for i, d in enumerate(order):
        p, m = float(np.mean(d["best_src_r2"])), d["r2"]["k8"]["train_k"]
        a2 = d["label"] == "8B → 32B"
        b.plot([p, m], [i, i], color=C_GRID, linewidth=3, zorder=1)
        b.scatter([p], [i], s=60, color=C_K1, zorder=2, label="best single layer, same head (k = 1 probe)" if i == 0 else None)
        b.scatter([m], [i], s=60, color=C_K8, zorder=2, label="mapper: 8 layers, all heads" if i == 0 else None)
        b.text(m + 0.012, i, f"+{m - p:.2f}", va="center", fontsize=8.5, color=C_INK,
               fontweight="bold" if a2 else "normal")
    b.set_yticks(range(len(order)), [d["label"] for d in order], fontsize=9)
    b.set_ylim(len(order) - 0.5, -0.5)
    b.set_xlim(0.35, 0.86)
    b.set_xlabel("in-sample key R²", fontsize=8.5, color=C_REF)
    b.set_title("The flatter the probe, the more the mapper adds", loc="left", fontsize=9.5, color=C_INK)
    b.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))

    for ax in (a, b):
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.8)
    fig.suptitle("Without shared layers the 32B's probe goes flat, but the mapper still keeps 94.5%",
                 x=0.06, ha="left", fontsize=11, color=C_INK, y=1.02)
    fig.tight_layout()
    save(fig, "fig10_scale_vs_copies.png")


PAIR_COLOURS = ["#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"]  # validated; avoids the config colours


def _partner_grids():
    return {p["label"]: torch.load(RES / p["probe"], weights_only=False)["r2"]["k_content"]
            .float().mean(-1).numpy() for p in PAIRS}


def _partner_colour(lab):
    return C_BOTH if DIFFERS[lab] == "depth and width" else C_ONE


def fig_partner_example():
    """Fig 5: one target layer scored against every source layer, for a pair where one source layer
    stands out (4B -> 8B, 8B layer 21) and one where none does (8B -> 32B, 32B layer 21). Both sources have 36 layers,
    so the two lines share one axis. Filled dot = best source layer, open dot = second best."""
    from matplotlib.lines import Line2D
    grids = _partner_grids()
    # One target layer per pair whose best-minus-second-best gap is the pair's median
    # (8B layer 21: 0.199 vs median 0.198; 32B layer 21: 0.0067 vs median 0.0067), so neither
    # example is an extreme case.
    examples = [("4B → 8B", 21, (22.3, 0.67)), ("8B → 32B", 21, (3.0, 0.57))]
    with plt.rc_context(HOUSE):
        fig, ax = plt.subplots(figsize=(6.3, 2.4))
        ax.yaxis.grid(True, color=H_GRID, lw=0.6)
        ax.set_axisbelow(True)
        for lab, t, xy in examples:
            v = grids[lab][:, t]
            o = np.argsort(v)[::-1]
            c = _partner_colour(lab)
            ax.plot(np.arange(len(v)), v, color=c, lw=1.6)
            ax.scatter(o[0], v[o[0]], s=30, color=c, zorder=3, edgecolor="white", lw=0.8)
            ax.scatter(o[1], v[o[1]], s=30, facecolor="white", edgecolor=c, lw=1.2, zorder=3)
            tgt = lab.split("→ ")[1]
            ax.text(*xy, f"{lab}  ·  {DIFFERS[lab]}\ntarget: {tgt} layer {t}", color=c, fontsize=7.5,
                    va="top", ha="left", linespacing=1.4)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#555", markersize=5.5,
                                  label="best source layer"),
                           Line2D([], [], marker="o", ls="", markerfacecolor="white",
                                  markeredgecolor="#555", markersize=5.5, label="second best")],
                  frameon=False, fontsize=7.5, loc="upper left", ncol=2, handletextpad=0.2)
        ax.set_xlim(-0.5, 35.5)
        ax.set_ylim(0, 0.72)
        ax.set_xticks(range(0, 36, 5))
        ax.tick_params(axis="x", which="major", length=4)
        ax.set_xticks(range(0, 36), minor=True)  # one minor tick per source layer
        ax.tick_params(axis="x", which="minor", length=2.2, width=0.6, color="#6b6b6b")
        ax.set_xlabel("source layer")
        ax.set_ylabel("key R²")
        save_house(fig, "fig11a_partner_example.png")


def fig_partner():
    """Fig 6: for every pair, how far the best source layer leads the second best (left) against
    the retention gained from k = 1 to k = 8 (right)."""
    data = {d["label"]: d for d in (load_pair(p) for p in PAIRS)}
    grids = _partner_grids()
    with plt.rc_context(HOUSE):
        fig, axc = plt.subplots(figsize=(6.3, 2.5))
        scale, mid = 50, 4.0  # R² gap (0-0.2) drawn at 50x so both halves share one axis
        for i, lab in enumerate(ORDER):
            top2 = np.sort(grids[lab], 0)[-2:]
            gap = float((top2[1] - top2[0]).mean())
            r = data[lab]["retention"]
            gain = round(r["k8"], 1) - round(r["k1"], 1)  # matches the rounded Fig 2 labels
            y, c = -i, _partner_colour(lab)
            axc.barh(y, -gap * scale, left=-mid, height=0.56, color=c)
            axc.text(-mid - gap * scale - 0.25, y, f"{gap:.2f}", ha="right", va="center", fontsize=8)
            axc.barh(y, gain, left=mid, height=0.56, color=c)
            axc.text(mid + gain + 0.25, y, f"+{gain:.1f}", ha="left", va="center", fontsize=8)
            axc.text(0, y + 0.14, lab, ha="center", va="center", fontsize=8.5)
            axc.text(0, y - 0.24, DIFFERS[lab], ha="center", va="center", fontsize=7, color=H_SUB)
        for sp in ("left", "bottom"):
            axc.spines[sp].set_visible(False)
        axc.set_yticks([])
        axc.set_xticks([])
        axc.set_xlim(-mid - 0.24 * scale, mid + 15.5)
        axc.set_ylim(-4.5, 0.95)
        axc.text(-mid, 0.78, "best minus second-best key R²", ha="right", va="center", fontsize=8,
                 color=H_MUTED)
        axc.text(mid, 0.78, "retention gain, k = 1 to k = 8 (points)", ha="left", va="center",
                 fontsize=8, color=H_MUTED)
        save_house(fig, "fig11b_partner_summary.png")


def fig_mapper_gain(data):
    """Blog Fig 8: in-sample key R² of the best single source layer (k = 1 probe, same head) against
    the full k = 8, all-heads mapper, for every pair. Both are in-sample, so the gap is the features."""
    by = {d["label"]: d for d in data}
    with plt.rc_context(HOUSE):
        fig, ax = plt.subplots(figsize=(6.3, 2.5))
        ax.xaxis.grid(True, color=H_GRID, lw=0.6)
        ax.set_axisbelow(True)
        for i, lab in enumerate(ORDER):
            d = by[lab]
            p, m = float(np.mean(d["best_src_r2"])), d["r2"]["k8"]["train_k"]
            ax.plot([p, m], [i, i], color="#dcdcdc", lw=2.5, zorder=1)
            ax.scatter([p], [i], s=42, color=C_K1, zorder=2, edgecolor="white", lw=0.8,
                       label="best single source layer (k = 1)" if i == 0 else None)
            ax.scatter([m], [i], s=42, color=C_K8, zorder=2, edgecolor="white", lw=0.8,
                       label="mapper: 8 layers, all heads (k = 8)" if i == 0 else None)
            ax.text(m + 0.012, i, f"+{m - p:.2f}", va="center", fontsize=8)
        ax.set_yticks(range(len(ORDER)), [f"{l}\n{DIFFERS[l]}" for l in ORDER])
        for t in ax.get_yticklabels():
            t.set_linespacing(1.3)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(ORDER) - 0.5, -0.5)
        ax.set_xlim(0.35, 0.86)
        ax.set_xlabel("in-sample key R²")
        ax.spines["left"].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.45, 1.0),
                  handletextpad=0.3)
        save_house(fig, "fig12_mapper_gain.png")


def fig_heads_house(data):
    """Blog Fig 9: HellaSwag retention with same-head features against all-heads features. Same-head
    runs exist for 0.6B -> 1.7B (k = 1 and k = 8) and 14B -> 32B (k = 8) only."""
    s, b = data[0]["hellaswag"], data[3]["hellaswag"]
    rows = [("0.6B → 1.7B, k = 1", s["k1_samehead"], s["k1"], s["standalone"]),
            ("0.6B → 1.7B, k = 8", s["k8_samehead"], s["k8"], s["standalone"]),
            ("14B → 32B, k = 8", b["k8_samehead"], b["k8"], b["standalone"])]
    with plt.rc_context(HOUSE):
        fig, ax = plt.subplots(figsize=(6.3, 1.8))
        ax.xaxis.grid(True, color=H_GRID, lw=0.6)
        ax.set_axisbelow(True)
        for i, (name, same, allh, sa) in enumerate(rows):
            a, c = 100 * same / sa, 100 * allh / sa
            ax.plot([a, c], [i, i], color="#dcdcdc", lw=2.5, zorder=1)
            ax.scatter([a], [i], s=42, color="#9a9a9a", zorder=2, edgecolor="white", lw=0.8,
                       label="same-numbered head only" if i == 0 else None)
            ax.scatter([c], [i], s=42, color=C_K8, zorder=2, edgecolor="white", lw=0.8,
                       label="all 8 heads" if i == 0 else None)
            ax.text(c + 0.4, i, f"{c:.1f}%  (+{c - a:.1f})", va="center", fontsize=8)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(79, 103)
        ax.set_xlabel("HellaSwag retention (%)")
        ax.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.45, 1.0),
                  handletextpad=0.3)
        save_house(fig, "fig13_heads.png")


def main():
    data = [load_pair(p) for p in PAIRS]
    fig_scale_vs_copies(data)
    fig_speedup()
    fig_lineage()
    fig_same_target()
    fig_retention(data)
    fig_alignment(data)
    fig_heatmaps(data)
    fig_heads(data)
    fig_heldout(data)
    fig_partner_example()
    fig_partner()
    fig_mapper_gain(data)
    fig_heads_house(data)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "writeup_data.json").write_text(json.dumps(data))
    print("wrote", OUT / "writeup_data.json")


if __name__ == "__main__":
    main()
