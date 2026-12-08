"""Figures for docs/report (static PNG). Every number is read from research/runs, never typed in.

  .venv/Scripts/python.exe scripts/make_report_figures.py --closedloop runs/<id>-closedloop-main
      [--closedloop-gpu runs/<id>-closedloop-gpu] [--calibration runs/<id>-calibration-v2]

Palette: reference categorical slots 1-4 (validated: CVD dE 11.8, normal 23.8; contrast WARN ->
every figure has an exact-number table beside it in the report).
"""
import argparse
import glob
import math
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)
sys.path.insert(0, os.path.join(RESEARCH, "scripts"))
OUT = os.path.join(RESEARCH, "..", "docs", "report", "figures")
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 200,
                     "figure.facecolor": "white"})


# --print: draw the charts at the LaTeX report's column width (15 cm), with multi-panel charts
# stacked, so that their text prints at 6-9 pt instead of being shrunk to about 4-5 pt.
PRINT = False


def _save(fig, name):
    """PNG for the HTML/Markdown report and a vector PDF of the same figure; with --print only
    <name>_print.pdf, the print-sized variant used by the LaTeX report (same data, other layout)."""
    if PRINT:
        fig.savefig(os.path.join(OUT, name + "_print.pdf"))
        return
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _bars(ax, groups, series, width=0.2):
    n = len(series)
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width, color=C[i], label=name,
               edgecolor="white", linewidth=1.0)
    ax.set_xticks(x, groups)
    return x


GPU_SD = os.path.join(RESEARCH, "runs", "cloud-v1", "runs", "20261207-011409-improve-sd-final5")
CLASSIC = os.path.join(RESEARCH, "runs", "20261205-143254-improve-classic")


def _hybrid(logit_files_by_subject):
    import improve_report as R
    out = []
    for s in range(1, 10):
        P = R.softmax(np.mean([np.load(f) for f in logit_files_by_subject(s)], 0))
        Q = np.load(os.path.join(CLASSIC, f"fbts_lr_ea_sd_A{s:02d}_proba.npy"))
        out.append(100 * float(((0.5 * P + 0.5 * Q).argmax(1) == R.labels_E(s)).mean()))
    return out


def sd_series():
    import improve_report as R
    runs = os.path.join(RESEARCH, "runs")

    def per_subject(dirs, variant):
        acc = {}
        for d in dirs:
            for r in R.jobs(d):
                if r["variant"] == variant:
                    acc.setdefault(r["subject"], []).append(r["accuracy"])
        return [100 * float(np.mean(acc[s])) for s in range(1, 10)]

    ft = sorted(glob.glob(os.path.join(runs, "*-improve-ft-ft*")))
    cpu_hyb = _hybrid(lambda s: [f for d in ft for f in glob.glob(os.path.join(d, f"plus_recon_A{s:02d}_s*_fNone_logits.npy"))])
    gpu_hyb = _hybrid(lambda s: glob.glob(os.path.join(GPU_SD, f"atc_dual_recon_A{s:02d}_s*_fNone_logits.npy")))
    return [("SFE-GAT (paper, reported)", list(R.PAPER_SD)),
            ("CPU: SFE-GAT+ ⊕ FB-TS hybrid (pre-registered)", cpu_hyb),
            ("GPU: ATC-dual SFE-GAT+, single model (5-seed mean)", per_subject([GPU_SD], "atc_dual_recon")),
            ("GPU: ATC-dual SFE-GAT+ ⊕ FB-TS hybrid (same rule as CPU)", gpu_hyb)]


def fig_sd():
    ser = sd_series()
    groups = [f"A{s:02d}" for s in range(1, 10)] + ["Mean"]
    ser = [(n, v + [float(np.mean(v))]) for n, v in ser]
    fig, ax = plt.subplots(figsize=(6.4, 4.6) if PRINT else (8.6, 3.4))
    if PRINT:   # the means go into the legend: rotated labels would overlap on the narrower bars
        x = _bars(ax, groups, [(f"{n}: mean {np.floor(v[-1] * 100) / 100:.2f}", v) for n, v in ser])
    else:
        x = _bars(ax, groups, ser)
        for i, (_, v) in enumerate(ser):
            ax.text(x[-1] + (i - 1.5) * 0.2, v[-1] + 1.0, f"{np.floor(v[-1] * 100) / 100:.2f}", ha="center",
                    va="bottom", fontsize=6.5, color=INK, rotation=90)
    ax.set_ylim(0, 100 if PRINT else 112)
    ax.set_ylabel("Session-E accuracy (%)")
    if PRINT:   # in the legend: a text label would sit on the first bar
        ax.axhline(25, color=INK2, lw=0.8, ls=":", label="chance level (25 %)")
    else:
        ax.axhline(25, color=INK2, lw=0.8, ls=":")
        ax.text(-0.62, 26, "chance", fontsize=7, color=INK2, ha="left", va="bottom")
    _style(ax)
    ax.set_title("Subject-dependent T → E accuracy on BCI IV-2a (4 classes)", loc="left")
    if PRINT:
        ax.legend(ncol=1, fontsize=7.0, loc="upper left", bbox_to_anchor=(0, -0.09))
    else:
        ax.legend(ncol=2, fontsize=7.0, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    _save(fig, "fig2_sd_accuracy")
    plt.close(fig)
    return ser


def fig_closedloop(entries, lam):
    """entries: [(legend label, metrics dict, decoder name)]; one bar series per entry."""
    conds = ["C0", "C1", "C2", "C3", "C4", "C5"]
    short = ["C0\ndecoder\nonly", "C1\n+Bayes\nintent", "C2\n+KG\nprior", "C3\n+ErrP\nundo", "C4\n+ErrP\n2nd-best",
             "C5\nfull\nCL"]
    panels = [("success_rate", "Goal success (%)", 100), ("wrong_exec_per_100", "Wrong actions / 100 goals", 1),
              ("goals_per_min", "Completed goals / min", 1)]
    if PRINT:   # three full-width panels, one under the other
        short = [s.replace("\n", " ", 2).replace(" ", "\n", 1) for s in short]
        fig, axs = plt.subplots(3, 1, figsize=(6.4, 7.6))
    else:
        fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.3))
    for ax, (k, title, mult) in zip(axs, panels):
        ser = [(label, [mult * m["sim"][d][lam][c]["mean"][k] for c in conds]) for label, m, d in entries]
        _bars(ax, short, ser, width=0.36)
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(axis="x", labelsize=7.5 if PRINT else 6.5)
        _style(ax)
    h, lab = axs[0].get_legend_handles_labels()
    sep = ":\n" if PRINT else ": "
    fig.suptitle(f"Closed-loop simulation (λ = {lam}){sep}real IV-2a posteriors, real ErrP rates; "
                 "mean of 9 subjects × 6 ErrP pairings", fontsize=8.5, color=INK2, x=0.01, ha="left")
    if PRINT:
        fig.legend(h, lab, ncol=1, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.005, 0.945))
        fig.tight_layout(rect=(0, 0, 1, 0.885))
        fig.subplots_adjust(top=0.85)   # first panel right under the legend
    else:
        fig.legend(h, lab, ncol=2, fontsize=7.5, loc="upper right", bbox_to_anchor=(0.99, 0.955))
        fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig4_closed_loop")
    plt.close(fig)


def fig_adapt(m, eta):
    decs = list(m["adapt"].keys())
    labels = [d.replace("Hybrid (SFE-GAT+ FT + FB-TS)", "Hybrid\n(FT + FB-TS)").replace(" (", "\n(") for d in decs]
    ser = [("No adaptation", [100 * m["adapt"][d][eta]["none"]["mean"] for d in decs], "o"),
           ("ErrP-gated bias adaptation (simulated ErrP)", [100 * m["adapt"][d][eta]["errp"]["mean"] for d in decs], "D"),
           ("True-label adaptation (upper bound)", [100 * m["adapt"][d][eta]["oracle"]["mean"] for d in decs], "s")]
    fig, ax = plt.subplots(figsize=(6.4, 4.0) if PRINT else (8.0, 3.3))
    x = np.arange(len(decs))
    for i, (name, v, mk) in enumerate(ser):
        ax.plot(x + (i - 1) * 0.18, v, mk, ms=7, color=C[i], label=name, mec="white", mew=1.2, ls="none")
    for j in range(len(decs)):
        ax.annotate("", xy=(x[j], ser[1][1][j]), xytext=(x[j] - 0.18, ser[0][1][j]),
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=1))
        ax.text(x[j], max(ser[1][1][j], ser[2][1][j]) + 0.9, f"{math.floor((ser[1][1][j] - ser[0][1][j]) * 100) / 100:+.2f} pp", ha="center",
                fontsize=7, color=INK)
    ax.axhline(77.70, color=INK2, lw=0.9, ls="--")
    ax.text(len(decs) - 0.55, 78.0, "SFE-GAT paper, open loop: 77.70", fontsize=7, color=INK2, ha="right")
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(decs) - 0.5)
    ax.set_ylim(60, 82)
    ax.set_ylabel("Session-E accuracy (%)")
    ax.tick_params(axis="x", labelsize=7.5)
    _style(ax)
    sep = "\n" if PRINT else " "
    ax.set_title(f"Prequential ErrP-gated bias adaptation on session E{sep}(eta = {eta}, simulated ErrP outcomes)", loc="left")
    ax.legend(fontsize=7, loc="upper left", ncol=1 if PRINT else 3, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    _save(fig, "fig3_adaptation")
    plt.close(fig)


def _end_labels(ax, x, ys, texts, gap):
    """Direct labels at the line ends, nudged apart vertically (text in ink, not series colour)."""
    order = np.argsort(ys)
    pos = [ys[i] for i in order]
    for j in range(1, len(pos)):
        pos[j] = max(pos[j], pos[j - 1] + gap)
    for j, i in enumerate(order):
        ax.text(x, pos[j], texts[i], fontsize=6.8, color=INK, va="center", ha="left")


def fig_calibration(cal):
    """Fig. 5 (v2 GPU run, scripts/calibration_v2.py): a new user's session-E accuracy against the
    number of labelled calibration trials, single models (mean of 3 seeds; bar = range over seeds),
    and the closed loop (simulation) for the same decoders."""
    m = json.load(open(os.path.join(cal, "metrics.json")))
    models = json.load(open(os.path.join(cal, "config.json")))["models"]
    levels = ["loso", "k5", "k10", "k20", "k72"]
    mins = [m["minutes"][lv] for lv in levels[1:]]
    up = lambda b: math.ceil(b * 10 - 1e-9) / 10   # noqa: E731  (upper estimate rounded UP: never understate)
    ticks = ["0\n(LOSO)"] + [f"{k}\n≈{a:.1f}-{up(b):.1f} min" for k, (a, b) in zip((5, 10, 20), mins[:3])] \
        + [f"72 = all of T\n≈{mins[3][0]:.1f}-{up(mins[3][1]):.1f} min"]
    xs = np.arange(len(levels), dtype=float)
    if PRINT:   # the two panels one under the other, each at the full column width
        fig, axs = plt.subplots(2, 1, figsize=(6.4, 7.8))
    else:
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    ends, names = [], []
    for i, (mk, label) in enumerate(models.items()):
        acc = m["accuracy"][mk]
        off = (i - 1.5) * 0.07
        y = [100 * acc[lv]["single"]["correct"] / acc[lv]["single"]["n"] for lv in levels]
        lo = [100 * min(acc[lv]["single"]["per_seed_pooled"]) for lv in levels]
        hi = [100 * max(acc[lv]["single"]["per_seed_pooled"]) for lv in levels]
        ax.vlines(xs + off, lo, hi, color=C[i], lw=1.0, alpha=0.9)
        ax.plot(xs + off, y, "-o", color=C[i], lw=1.6, ms=5.5, mec="white", mew=1.0, label=label)
        ad = 100 * acc["adabn"]["single"]["correct"] / acc["adabn"]["single"]["n"]
        ax.plot([off], [ad], "o", mfc="white", mec=C[i], mew=1.4, ms=5.5)
        ends.append(y[-1])
        names.append(label.split(" (")[0])
    _end_labels(ax, xs[-1] + 0.2, ends, names, gap=1.9)
    ax.axhline(66.59, color=INK2, lw=0.9, ls="--")
    ax.text(-0.3, 66.59 + 0.4, "paper LOSO (no labels of the new user): 66.59", fontsize=6.5,
            color=INK2, ha="left", va="bottom")
    ax.axhline(77.70, color=INK2, lw=0.9, ls=":")
    ax.text(-0.3, 77.70 + 0.4, "paper SD (all of T, from scratch): 77.70", fontsize=6.5, color=INK2,
            ha="left", va="bottom")
    ax.plot([], [], "o", mfc="white", mec=INK2, mew=1.4, ms=5.5, ls="none", label="open marker: + AdaBN (label-free)")
    ax.plot([], [], "|", color=INK2, ms=9, ls="none", label="bar: range over the 3 seeds")
    ax.set_xticks(xs, ticks)
    ax.tick_params(axis="x", labelsize=6.6)
    ax.set_xlim(-0.35, xs[-1] + 0.95)
    ax.set_ylim(44, 81)
    ax.set_xlabel("Labelled calibration trials per class from the new user's own session T", fontsize=7.5)
    ax.set_ylabel("Session-E accuracy (%)")
    _style(ax)
    ax.set_title("(a) Single-trial accuracy (single models, mean of 3 seeds)", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.4, loc="lower right", ncol=1)
    ax = axs[1]
    for i, mk in enumerate(models):
        sim = m["sim"][mk]
        off = (i - 1.5) * 0.07
        c0 = [100 * sim[lv]["C0"]["mean_over_seeds"]["success_rate"] for lv in levels]
        c5 = [100 * sim[lv]["C5"]["mean_over_seeds"]["success_rate"] for lv in levels]
        ax.plot(xs + off, c5, "-o", color=C[i], lw=1.6, ms=5.5, mec="white", mew=1.0)
        ax.plot(xs + off, c0, "--o", color=C[i], lw=1.0, ms=4.5, mfc="white", mec=C[i], mew=1.2)
    ax.plot([], [], "-o", color=INK2, lw=1.6, ms=5.5, mec="white", label="C5 full SilentAssist-CL")
    ax.plot([], [], "--o", color=INK2, lw=1.0, ms=4.5, mfc="white", mec=INK2, label="C0 decoder only (open loop)")
    ax.set_xticks(xs, ticks)
    ax.tick_params(axis="x", labelsize=6.6)
    ax.set_xlim(-0.35, xs[-1] + 0.35)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Goal success (%)")
    _style(ax)
    ax.set_title("(b) Closed loop, SIMULATION (λ = 0.5, temperature 1)", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.6, loc="lower right")
    sep = "\n" if PRINT else " "
    fig.suptitle("A new user (second GPU run): LOSO model fine-tuned on k labelled trials per class of the user's"
                 f"{sep}session T; test: session E", fontsize=8.5, color=INK2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94 if PRINT else 0.95))
    if PRINT:
        fig.subplots_adjust(top=0.905)   # panel (a) right under the two-line title
    _save(fig, "fig5_calibration")
    plt.close(fig)


def _box(ax, x, y, w, h, text, fc, ec, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, a, b, color=INK2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, color=color, lw=1, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    blue, blue_e = "#e8f1fc", C[0]
    orng, orng_e = "#fdeee6", C[1]
    aqua, aqua_e = "#e3f7f2", C[2]
    grey, grey_e = "#f4f4f4", "#9e9e9e"
    # row 1: forward path
    _box(ax, 0.005, 0.62, 0.10, 0.24, "Raw EEG\n22 ch\n4-40 Hz,\n125 Hz", grey, grey_e)
    _box(ax, 0.125, 0.62, 0.11, 0.24, "Euclidean\nAlignment\n(per session,\nlabel-free)", grey, grey_e)
    _box(ax, 0.26, 0.50, 0.37, 0.41, "", blue, blue_e)
    ax.text(0.445, 0.884, "ATC-dual SFE-GAT+ decoder (graph + ATCNet branches)", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=INK)
    _box(ax, 0.27, 0.735, 0.105, 0.125, "learned FIR\nbank (8 filters)", "white", blue_e, fs=6.4)
    _box(ax, 0.39, 0.735, 0.11, 0.125, "PLV-graph\nspatial filter\n(signed, learned)", "white", blue_e, fs=6.4)
    _box(ax, 0.515, 0.735, 0.105, 0.125, "log power in\n4 segments\n= node features", "white", blue_e, fs=6.4)
    _box(ax, 0.27, 0.635, 0.35, 0.08, "graph branch: stem GATv2 -> 3 x evolution block\n"
         "[GATv2, BN, GAE, MC edge mask] -> GATv2, BN -> flatten", "white", blue_e, fs=5.6)
    _box(ax, 0.27, 0.515, 0.35, 0.10, "ATCNet branch [Altaheri22]: temporal + spatial conv\n"
         "-> 5 windows x (multi-head attention -> TCN) -> 32-d\n"
         "fused with the graph embedding -> one linear head", "white", blue_e, fs=5.6)
    _box(ax, 0.66, 0.555, 0.17, 0.355, "Bayesian intent\ninference\n\nbelief b(goal)\n"
         "p(token) = sum b [opt = token]\ndecide argmax\np_MI(token | x) p(token)", orng, orng_e, fs=6.6)
    _box(ax, 0.855, 0.62, 0.14, 0.24, "Interface +\nhome action\n(4 MI tokens:\nPREV / NEXT /\nSELECT / BACK)",
         grey, grey_e, fs=6.6)
    # row 2
    _box(ax, 0.26, 0.30, 0.37, 0.15, "FB-TS + LR (Riemannian tangent space, EA)\n"
         "pre-registered fusion: 1/2 decoder + 1/2 FB-TS\n-> temperature-calibrated p(class | x)",
         grey, grey_e, fs=6.6)
    _box(ax, 0.66, 0.28, 0.17, 0.20, "CogLign KG (SAREF / BOT)\ngoal prior P_KG:\nfeasibility f_X, room f_S,\n"
         "confirmed history", orng, orng_e, fs=6.4)
    _box(ax, 0.855, 0.28, 0.14, 0.24, "ErrP detector\nFCz/Cz, 0.2-0.7 s\nshrinkage LDA\n(BNCI 013-2015)\n"
         "TPR / FPR measured\ncross-session", aqua, aqua_e, fs=6.2)
    # row 3
    _box(ax, 0.26, 0.04, 0.735, 0.15, "ErrP-driven feedback   (1) rollback of the step / action + 2nd-best re-decision   "
         "(2) ErrP evidence updates b(goal)\n(3) only ErrP-confirmed actions enter the KG history   "
         "(4) ErrP-gated online bias adaptation of the decoder", aqua, aqua_e, fs=6.6)
    # forward arrows
    _arrow(ax, (0.105, 0.74), (0.125, 0.74))
    _arrow(ax, (0.235, 0.78), (0.27, 0.80))
    _arrow(ax, (0.235, 0.66), (0.27, 0.565))
    _arrow(ax, (0.375, 0.80), (0.39, 0.80))
    _arrow(ax, (0.50, 0.80), (0.515, 0.80))
    _arrow(ax, (0.567, 0.735), (0.567, 0.715))
    _arrow(ax, (0.18, 0.62), (0.26, 0.375), rad=0.25)
    _arrow(ax, (0.63, 0.73), (0.66, 0.73))
    _arrow(ax, (0.63, 0.40), (0.66, 0.60))
    _arrow(ax, (0.745, 0.48), (0.745, 0.555))
    _arrow(ax, (0.83, 0.74), (0.855, 0.74))
    _arrow(ax, (0.94, 0.62), (0.94, 0.52))
    _arrow(ax, (0.925, 0.28), (0.925, 0.19), color=aqua_e)
    # feedback arrows (dashed)
    _arrow(ax, (0.875, 0.52), (0.875, 0.62), color=aqua_e, ls="--")
    ax.text(0.868, 0.57, "(1)", fontsize=6.2, color=aqua_e, ha="right", va="center")
    _arrow(ax, (0.843, 0.19), (0.828, 0.57), color=aqua_e, ls="--")
    ax.text(0.846, 0.43, "(2)", fontsize=6.2, color=aqua_e, ha="left", va="center")
    _arrow(ax, (0.745, 0.19), (0.745, 0.28), color=aqua_e, ls="--")
    ax.text(0.752, 0.235, "(3)", fontsize=6.2, color=aqua_e, ha="left", va="center")
    _arrow(ax, (0.445, 0.19), (0.445, 0.30), color=aqua_e, ls="--")
    ax.text(0.452, 0.245, "(4)", fontsize=6.2, color=aqua_e, ha="left", va="center")
    ax.text(0.005, 0.975, "SilentAssist-CL: a knowledge-guided, error-aware closed loop around a graph-attention MI decoder",
            fontsize=9, fontweight="bold", color=INK, va="top")
    ax.text(0.005, 0.005, "Solid: forward pass per MI trial. Dashed: ErrP-driven feedback, numbered as in Section 4.3.",
            fontsize=6.8, color=INK2)
    fig.savefig(os.path.join(OUT, "fig1_architecture.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--closedloop", required=True)
    ap.add_argument("--closedloop-gpu", default=None, help="closed-loop run with the GPU decoders (fig. 4)")
    ap.add_argument("--calibration", default=None, help="runs/<id>-calibration-v2 (fig. 5, v2 GPU run)")
    ap.add_argument("--print", action="store_true", dest="print_size",
                    help="write only the print-sized PDFs (<name>_print.pdf) used by docs/report/latex")
    a = ap.parse_args()
    global PRINT
    PRINT = a.print_size
    os.makedirs(OUT, exist_ok=True)
    if a.calibration:
        fig_calibration(a.calibration)
    m = json.load(open(os.path.join(a.closedloop, "metrics.json")))
    cfg = json.load(open(os.path.join(a.closedloop, "config.json")))["config"]
    if not PRINT:   # the LaTeX report draws the architecture in TikZ
        fig_architecture()
    ser = fig_sd()
    lam = str(cfg["sim"]["primary_lambda"])
    acc = lambda mm, d: f"{math.floor(10000 * mm['decoders'][d]['E_acc_mean'] + 1e-9) / 100:.2f}"  # noqa: E731
    cpu = "Hybrid (SFE-GAT+ FT + FB-TS)"
    entries = [(f"CPU hybrid (SFE-GAT+ FT ⊕ FB-TS; {acc(m, cpu)} % single-trial)", m, cpu)]
    if a.closedloop_gpu:
        g = json.load(open(os.path.join(a.closedloop_gpu, "metrics.json")))
        gpu = "Hybrid GPU (ATC-dual + FB-TS)"
        entries.append((f"GPU hybrid (ATC-dual SFE-GAT+ ⊕ FB-TS; {acc(g, gpu)} % single-trial)", g, gpu))
    else:
        entries.insert(0, ("SFE-GAT+ (pretrain+FT)", m, "SFE-GAT+ (pretrain+FT)"))
    fig_closedloop(entries, lam)
    fig_adapt(m, str(cfg["adapt"]["eta"]))
    for n, v in ser:
        print(f"{n:<48s} mean {np.mean(v[:-1]):.4f}")
    print("figures ->", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
