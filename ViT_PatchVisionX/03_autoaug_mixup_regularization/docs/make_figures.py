"""Figures, animation and tables for ViT_PatchVisionX/03_autoaug_mixup_regularization/README.md (PatchVision-X only).

    python docs/make_figures.py            (from inside ViT_PatchVisionX/03_autoaug_mixup_regularization/)

Reads the round-03 run results/patchvision_x/r8_mixup_cutmix/seed42/ and compares it with round 01 `full`, round 01 E4
(../01_strongaug_mixup_cutmix/results/{full,ovf5_dp0.3_autoaug}/seed42/), round 02 r8
(../02_autoaug_nomix_regularization/results/patchvision_x/r8_combined/seed42/) and, for the cross-model figure, the
final round-02 runs of the plain ViT and the CNNs. Writes docs/figures/*.png, docs/animations/*.gif, docs/tables/*.md
and docs/facts.txt.
"""
from __future__ import annotations

import json
import re
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = Path(__file__).resolve().parents[1]                       # ViT_PatchVisionX/03_autoaug_mixup_regularization/
REPO = HERE.parents[1]
PVX = HERE.parent
R03 = HERE / "results" / "patchvision_x" / "r8_mixup_cutmix" / "seed42"
RUNS = {  # key: (label, folder, colour)
    "full": ("Round 01 `full`", PVX / "01_strongaug_mixup_cutmix" / "results" / "full" / "seed42", "#bdbdbd"),
    "e4": ("Round 01 E4", PVX / "01_strongaug_mixup_cutmix" / "results" / "ovf5_dp0.3_autoaug" / "seed42", "#6a51a3"),
    "r8_02": ("Round 02 r8", PVX / "02_autoaug_nomix_regularization" / "results" / "patchvision_x" / "r8_combined"
              / "seed42", "#4292c6"),
    "r8_03": ("Round 03 r8 + Mixup/CutMix", R03, "#c0392b"),
}
R02_ALL = PVX / "02_autoaug_nomix_regularization" / "results" / "patchvision_x"
OTHERS = {"Plain ViT (round 02 r8)": REPO / "Vision_Transformer" / "02_autoaug_nomix_regularization" / "results"
          / "vit_base" / "r8_combined" / "seed42",
          "CNN small (round 02 r8)": REPO / "CNN_Baseline" / "02_autoaug_nomix_regularization" / "results" / "cnn_small"
          / "r8_combined" / "seed42",
          "CNN large (round 02 r8)": REPO / "CNN_Baseline" / "02_autoaug_nomix_regularization" / "results" / "cnn_large"
          / "r8_combined" / "seed42"}
FIG, ANI, TAB = HERE / "docs" / "figures", HERE / "docs" / "animations", HERE / "docs" / "tables"
for d in (FIG, ANI, TAB):
    d.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11.5})
NAME = "PatchVision-X (4.27 M)"
NEW = "r8_03"
FACTS: list[str] = []


def fact(s):
    FACTS.append(s)
    print(s)


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def header(fig, title, sub, top=0.9):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.925, sub, fontsize=9, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, top))


def grid(a, axis="y"):
    a.grid(axis=axis, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def lab(k):
    return RUNS[k][0]


def col(k):
    return RUNS[k][2]


def path(k):
    return RUNS[k][1]


def row(k):
    return json.loads((path(k) / "test_metrics.json").read_text())["row"]


def hist(k):
    return pd.read_csv(path(k) / "history.csv")


def correct(p):
    p = pd.read_csv(p / "test_predictions.csv").set_index("image_id")
    return p.pred == p.label


def mcnemar(ca, cb):
    cb = cb.loc[ca.index]
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n, k = n10 + n01, min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return (ca.mean() - cb.mean()) * 100, n10, n01, p


def mean_conf(k):
    return 100 * pd.read_csv(path(k) / "test_predictions.csv").confidence.mean()


# ------------------------------------------------------------------------------------------------------------
# 1. the four runs side by side
# ------------------------------------------------------------------------------------------------------------
def fig_overview():
    keys = list(RUNS)
    rows = {k: row(k) for k in keys}
    panels = [("Test top-1, %", "test_acc1", "{:.2f}", 0), ("Test top-5, %", "test_acc5", "{:.1f}", 0),
              ("Test macro-F1, %", "test_macro_f1", "{:.1f}", 0),
              ("Memorizing gap, points (lower = better)", "overfit_gap_clean_minus_val", "{:.1f}", 0),
              ("Calibration error ECE, % (lower = better)", "test_ece", "{:.1f}", 0),
              ("Attention inside the bird box", "test_attn_in_box", "{:.2f}", 0.3)]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.4))
    x = np.arange(len(keys))
    for a, (title, key, fmt, lo) in zip(ax.flat, panels):
        v = [rows[k][key] for k in keys]
        a.bar(x, v, color=[col(k) for k in keys], width=0.64, edgecolor="white", linewidth=2)
        for xi, vi, k in zip(x, v, keys):
            a.text(xi, vi + (max(v) - lo) * 0.015, fmt.format(vi), ha="center", va="bottom", fontsize=9.5, color=INK,
                   fontweight="bold" if k == NEW else "normal")
        a.set_xticks(x, [lab(k).replace(" r8 + ", "\nr8 + ").replace("Round 0", "R0").replace(" `", "\n`")
                         .replace(" E4", "\nE4").replace(" r8", "\nr8") for k in keys], fontsize=8)
        a.set_ylim(lo, max(v) + (max(v) - lo) * 0.16)
        a.set_title(title, loc="left", fontsize=10.5)
        grid(a, "y")
    header(fig, f"{NAME}: round 03 against the three earlier best runs",
           "one seed (42), 5,794 test photos. Round 03 = round 02's r8 regularizers with Mixup/CutMix back on",
           top=0.92)
    savefig(fig, "pvx3_01_overview.png")
    for k in keys:
        r = rows[k]
        fact(f"{k}: val {r['val_acc1_at_best']:.2f} test {r['test_acc1']:.2f} top5 {r['test_acc5']:.2f} "
             f"f1 {r['test_macro_f1']:.2f} gap {r['overfit_gap_clean_minus_val']:.1f} ece {r['test_ece']:.2f} "
             f"attn {r['test_attn_in_box']:.3f} best_ep {r['best_epoch']} epochs {r['epochs_run']} "
             f"{r['train_time_s'] / 60:.0f} min {r['sec_per_epoch']:.1f} s/ep conf {mean_conf(k):.1f}")


# ------------------------------------------------------------------------------------------------------------
# 2. paired tests: what each step bought
# ------------------------------------------------------------------------------------------------------------
def fig_paired():
    c = {k: correct(path(k)) for k in RUNS}
    pairs = [(NEW, "e4", "vs round 01 E4\n(drop-path 0.3→0.4, LS 0.1→0.2,\nWD 0.05→0.2)"),
             (NEW, "r8_02", "vs round 02 r8\n(only Mixup/CutMix\nturned back on)"),
             (NEW, "full", "vs round 01 `full`\n(everything since\nround 01)")]
    res = [mcnemar(c[a], c[b]) for a, b, _ in pairs]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
    a = ax[0]
    y = np.arange(len(pairs))[::-1]
    a.barh(y, [r[0] for r in res], color=[col(b) for _, b, _ in pairs], height=0.6, edgecolor="white", linewidth=2)
    for yi, r in zip(y, res):
        a.text(r[0] + 0.15, yi, f"+{r[0]:.2f} pts   p = {r[3]:.0e}", va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, [p[2] for p in pairs], fontsize=8.5)
    a.set_xlim(0, max(r[0] for r in res) * 1.55)
    a.set_xlabel("round 03 test top-1 minus the other run, points (paired, same photos)")
    a.set_title("How much round 03 gains", loc="left")
    grid(a, "x")
    a = ax[1]
    w = 0.38
    a.barh(y + w / 2, [r[1] for r in res], height=w, color=col(NEW), edgecolor="white", label="only round 03 right")
    a.barh(y - w / 2, [r[2] for r in res], height=w, color=[col(b) for _, b, _ in pairs], edgecolor="white")
    a.barh([np.nan], [0], color="#9e9e9e", label="only the other run right (its own colour)")
    for yi, r in zip(y, res):
        a.text(r[1] + 8, yi + w / 2, f"{r[1]}", va="center", fontsize=9, color=INK)
        a.text(r[2] + 8, yi - w / 2, f"{r[2]}", va="center", fontsize=9, color=INK)
    a.set_yticks(y, [f"vs {lab(b)}" for _, b, _ in pairs], fontsize=9)
    a.set_xlim(0, max(r[1] for r in res) * 1.15)
    a.set_xlabel("test photos where the two runs disagree")
    a.set_title("Photos fixed and broken", loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    grid(a, "x")
    header(fig, f"{NAME}: is round 03 really better?",
           "exact paired test (McNemar) on the 5,794 test photos; one seed (42)")
    savefig(fig, "pvx3_02_paired_tests.png")
    for (a_, b_, _), r in zip(pairs, res):
        fact(f"{a_} vs {b_}: diff {r[0]:+.2f} n10 {r[1]} n01 {r[2]} p {r[3]:.1e}")
    for a_, b_ in [("e4", "full"), ("r8_02", "full"), ("e4", "r8_02")]:
        r = mcnemar(c[a_], c[b_])
        fact(f"{a_} vs {b_}: diff {r[0]:+.2f} n10 {r[1]} n01 {r[2]} p {r[3]:.1e}")


# ------------------------------------------------------------------------------------------------------------
# 3. learning curves
# ------------------------------------------------------------------------------------------------------------
def fig_curves():
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for k in RUNS:
        h = hist(k)
        ax[0, 0].plot(h.epoch, h.val_acc1.rolling(9, center=True, min_periods=1).mean(), color=col(k), lw=1.9,
                      label=lab(k))
        ax[0, 1].plot(h.epoch, h.val_loss, color=col(k), lw=1.6)
        cl = h.dropna(subset=["clean_acc1"])
        ax[1, 0].plot(cl.epoch, cl.clean_acc1, color=col(k), lw=1.8)
        ax[1, 1].plot(cl.epoch, cl.clean_acc1 - cl.val_acc1, color=col(k), lw=1.8)
    ax[0, 0].set_title("Validation top-1, % (9-epoch smoothing)", loc="left")
    ax[0, 1].set_title("Validation loss", loc="left")
    ax[1, 0].set_title("Training photos, no augmentation: top-1, %", loc="left")
    ax[1, 1].set_title("Memorizing gap (clean train minus val), points", loc="left")
    for a in ax.flat:
        a.set_xlabel("epoch")
        grid(a, "both")
    ax[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
    header(fig, f"{NAME}: how training went",
           "round 01 `full` stopped early at epoch 213; the other three ran 300 epochs", top=0.93)
    savefig(fig, "pvx3_03_learning_curves.png")
    for k in RUNS:
        h = hist(k)
        cl = h.dropna(subset=["clean_acc1"])
        e99 = cl.loc[cl.clean_acc1 >= 99, "epoch"]
        vmin = h.loc[h.val_loss.idxmin()]
        fact(f"{k}: lowest val loss {vmin.val_loss:.3f} @ {int(vmin.epoch)}, final {h.val_loss.iloc[-1]:.3f}; "
             f"clean >=99 first @ {int(e99.iloc[0]) if len(e99) else None}; final clean {cl.clean_acc1.iloc[-1]:.1f}; "
             f"final gap {(cl.clean_acc1 - cl.val_acc1).iloc[-1]:.1f}; final gate mean {h.val_gate_mean.iloc[-1]:.3f} "
             f"sparsity {h.val_gate_sparsity.iloc[-1]:.4f}; final val {h.val_acc1.iloc[-1]:.2f}")
        for e in (50, 100, 150, 200, 250, 300):
            s = h[h.epoch == e]
            if len(s):
                fact(f"  {k} ep{e}: val {s.val_acc1.iloc[0]:.2f}")


# ------------------------------------------------------------------------------------------------------------
# 4. gap vs accuracy (round 02 runs in the background)
# ------------------------------------------------------------------------------------------------------------
def fig_gap():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for d in sorted(R02_ALL.glob("*/seed42/test_metrics.json")):
        r = json.loads(d.read_text())["row"]
        if "r8_combined" in str(d):
            continue
        ax.scatter(r["overfit_gap_clean_minus_val"], r["val_acc1_at_best"], s=60, color="#d9d9d9", zorder=2)
    ax.scatter([], [], s=60, color="#d9d9d9", label="round 02 r0 to r7")
    offs = {"full": (8, -12), "e4": (8, 6), "r8_02": (8, -12), "r8_03": (8, 6)}
    for k in RUNS:
        r = row(k)
        ax.scatter(r["overfit_gap_clean_minus_val"], r["val_acc1_at_best"], s=170, color=col(k), edgecolor="white",
                   linewidth=2, zorder=3)
        ax.annotate(lab(k), (r["overfit_gap_clean_minus_val"], r["val_acc1_at_best"]), xytext=offs[k],
                    textcoords="offset points", fontsize=9.5, color=INK,
                    fontweight="bold" if k == NEW else "normal")
    ax.text(0.03, 0.55, "goal: up and to the left\n(more accurate AND less memorizing)", transform=ax.transAxes,
            fontsize=9, color="#2a7a2a", va="top")
    ax.set_xlabel("memorizing gap at the chosen epoch: clean-training minus validation top-1 (points)")
    ax.set_ylabel("validation top-1, %")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    grid(ax, "both")
    header(fig, f"{NAME}: accuracy against memorizing", "each dot is one run, seed 42", top=0.9)
    savefig(fig, "pvx3_04_gap_vs_accuracy.png")


# ------------------------------------------------------------------------------------------------------------
# 5. EMA, attention, calibration
# ------------------------------------------------------------------------------------------------------------
def fig_ema():
    h = hist(NEW)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(h.epoch, h.valraw_acc1.rolling(5, center=True, min_periods=1).mean(), color="#9e9e9e", lw=1.8,
            label="raw (latest) weights")
    ax.plot(h.epoch, h.val_acc1.rolling(5, center=True, min_periods=1).mean(), color=col(NEW), lw=2,
            label="EMA (averaged) weights: what is evaluated")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation top-1, % (5-epoch smoothing)")
    ax.legend(frameon=False, loc="lower right")
    grid(ax, "both")
    gain = (h.val_acc1 - h.valraw_acc1)[h.epoch >= 50]
    header(fig, f"{NAME}, round 03: EMA weights vs raw weights",
           f"average gain after epoch 50: {gain.mean():+.1f} points; largest {gain.max():+.1f}", top=0.88)
    savefig(fig, "pvx3_05_ema_effect.png")
    fact(f"EMA gain r8_03 after ep50 mean {gain.mean():.2f} max {gain.max():.2f}")


def fig_attention():
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
    a = ax[0]
    keys = list(RUNS)
    y = np.arange(len(keys))[::-1]
    v = [row(k)["test_attn_in_box"] for k in keys]
    a.barh(y, v, color=[col(k) for k in keys], height=0.6, edgecolor="white", linewidth=2)
    for yi, vi in zip(y, v):
        a.text(vi + 0.005, yi, f"{vi:.2f}", va="center", fontsize=9.5, color=INK)
    a.axvline(0.34, color=INK, lw=1, ls="--")
    a.text(0.345, y[-1] - 0.45, "chance (box covers 34 %)", fontsize=8, color=MUTED)
    a.set_ylim(y[-1] - 0.6, y[0] + 0.45)
    a.set_yticks(y, [lab(k) for k in keys], fontsize=9)
    a.set_xlim(0.3, 0.78)
    a.set_xlabel("share of attention inside the bird box (test)")
    a.set_title("Where the model looks", loc="left")
    grid(a, "x")
    a = ax[1]
    for k in keys:
        h = hist(k)
        a.plot(h.epoch, h.val_attn_in_box.rolling(5, center=True, min_periods=1).mean(), color=col(k), lw=2,
               label=lab(k))
    a.axhline(0.34, color=INK, lw=1, ls="--")
    a.set_xlabel("epoch")
    a.set_ylabel("attention inside the box (validation, 5-epoch smoothing)")
    a.set_title("How it learns to look at the bird", loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    grid(a, "both")
    header(fig, f"{NAME}: does it look at the bird?",
           "the bird-box loss (weight 0.1) is on in every run; the box is never given to the model as input")
    savefig(fig, "pvx3_06_attention_on_bird.png")
    for k in keys:
        h = hist(k)
        i = h.val_attn_in_box.idxmax()
        fact(f"{k} val attn peak {h.val_attn_in_box[i]:.3f} @ {int(h.epoch[i])}, final {h.val_attn_in_box.iloc[-1]:.3f}")


def fig_calibration():
    keys = list(RUNS)
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]
    y = np.arange(len(keys))[::-1]
    acc = [row(k)["test_acc1"] for k in keys]
    conf = [mean_conf(k) for k in keys]
    a.barh(y + 0.19, acc, height=0.36, color=[col(k) for k in keys], edgecolor="white", label="right (test top-1)")
    a.barh(y - 0.19, conf, height=0.36, color="white", edgecolor=[col(k) for k in keys], linewidth=1.6, hatch="//",
           label="says (mean confidence)")
    for yi, ac, cf, k in zip(y, acc, conf, keys):
        a.text(ac + 0.5, yi + 0.19, f"right {ac:.1f} %", va="center", fontsize=8.5, color=INK)
        a.text(cf + 0.5, yi - 0.19, f"says {cf:.1f} %   (ECE {row(k)['test_ece']:.1f})", va="center", fontsize=8.5,
               color=MUTED)
    a.set_yticks(y, [lab(k) for k in keys], fontsize=9)
    a.set_xlim(0, 88)
    a.set_xlabel("%")
    a.set_title("How sure it is vs how often it is right", loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    grid(a, "x")
    a = ax[1]
    a.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    for k in keys:
        rel = pd.read_csv(path(k) / "test_reliability.csv")
        rel = rel[rel.fraction > 0.002]
        a.plot(rel.confidence, rel.accuracy, "-o", color=col(k), lw=2, ms=4.5, label=lab(k))
    a.set_xlabel("model's confidence")
    a.set_ylabel("actual accuracy")
    a.set_title("Reliability: is '70% sure' right 70% of the time?", loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    grid(a, "both")
    header(fig, f"{NAME}: are the confidence numbers honest?",
           "above the dashed line = under-confident (right more often than it says); below = over-confident")
    savefig(fig, "pvx3_07_calibration.png")


# ------------------------------------------------------------------------------------------------------------
# 6. did it improve on E4 (photo by photo + species)
# ------------------------------------------------------------------------------------------------------------
def fig_improvement(ref="e4", fname="pvx3_08_did_it_improve.png"):
    a, b = correct(path(NEW)), correct(path(ref))
    dd, n10, n01, p = mcnemar(a, b)
    b = b.loc[a.index]
    fo = pd.read_csv(path(ref) / "test_per_class.csv").set_index("class_name").f1
    fn = pd.read_csv(path(NEW) / "test_per_class.csv").set_index("class_name").f1.loc[fo.index]
    dlt = (fn - fo).sort_values()
    dlt[dlt.abs() < 1e-9] = 0.0
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    a0 = ax[0]
    cats = [("both right", int((a & b).sum()), "#bdbdbd"), ("only round 03\nright", n10, col(NEW)),
            (f"only {lab(ref).replace('Round', 'round')}\nright", n01, col(ref)),
            ("both wrong", int((~a & ~b).sum()), "#e0e0e0")]
    yy = np.arange(len(cats))[::-1]
    a0.barh(yy, [c[1] for c in cats], color=[c[2] for c in cats], height=0.6, edgecolor="white", linewidth=2)
    for yi, c in zip(yy, cats):
        a0.text(c[1] + 40, yi, f"{c[1]:,}", va="center", fontsize=10, color=INK)
    a0.set_yticks(yy, [c[0] for c in cats])
    a0.set_xlim(0, max(c[1] for c in cats) * 1.2)
    a0.set_xlabel("test photos (5,794)")
    a0.set_title(f"Photo by photo: {n10} vs {n01}, p = {p:.1g}", loc="left")
    grid(a0, "x")
    a1 = ax[1]
    x = np.arange(len(dlt))
    a1.bar(x, dlt.values, width=1.0, color=[col(NEW) if v > 0 else col(ref) for v in dlt.values], lw=0)
    a1.axhline(0, color=INK, lw=0.8)
    a1.axhline(dlt.median(), color=col(NEW), lw=1, ls="--")
    a1.text(2, dlt.median() + 1, f"median species {dlt.median():+.1f}", fontsize=9, color=INK)
    for nm in list(dlt.index[-2:]):
        i = dlt.index.get_loc(nm)
        a1.annotate(f"{nm} ({dlt[nm]:+.0f})", (i, dlt[nm]), xytext=(-6, -2), textcoords="offset points",
                    ha="right", va="center", fontsize=8.5, color=INK)
    a1.text(4, dlt.min() + 0.5, "biggest losses: " + ", ".join(f"{n} ({dlt[n]:+.0f})" for n in dlt.index[:2]),
            fontsize=8.5, color=INK, va="center")
    a1.set_ylim(dlt.min() - 3, dlt.max() + 3)
    a1.set_xticks([])
    a1.set_xlabel(f"200 species, sorted by change   ({int((dlt > 0).sum())} better, {int((dlt < 0).sum())} worse, "
                  f"{int((dlt == 0).sum())} unchanged)")
    a1.set_ylabel("F1 change, points")
    a1.set_title(f"Species by species: test F1, round 03 minus {lab(ref)}", loc="left")
    grid(a1, "y")
    header(fig, f"{NAME}: did it improve? Round 03 vs {lab(ref)}",
           "the same 5,794 test photos; p = exact paired test on the photos where the two models disagree")
    savefig(fig, fname)
    fact(f"r8_03 vs {ref}: diff {dd:+.2f} n10 {n10} n01 {n01} p {p:.1e}; both right {int((a & b).sum())} "
         f"both wrong {int((~a & ~b).sum())}; species better {int((dlt > 0).sum())} worse {int((dlt < 0).sum())} "
         f"same {int((dlt == 0).sum())} median {dlt.median():+.2f}")
    fact(f"  species gains vs {ref}: " + ", ".join(f"{n} {dlt[n]:+.1f}" for n in dlt.index[::-1][:3]) +
         " | losses: " + ", ".join(f"{n} {dlt[n]:+.1f}" for n in dlt.index[:3]))


def fig_species():
    pc = pd.read_csv(path(NEW) / "test_per_class.csv").sort_values("f1")
    worst, top = pc.head(10), pc.tail(10)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, dd, c, t in [(axs[0], top, "#08519c", "10 easiest species (test F1)"),
                         (axs[1], worst, "#c0395b", "10 hardest species (test F1)")]:
        ax.barh(dd.class_name, dd.f1, color=c)
        for yv, v in enumerate(dd.f1):
            ax.text(v + 1, yv, f"{v:.1f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_title(t, loc="left")
        ax.tick_params(axis="y", labelsize=8.5)
        grid(ax, "x")
    header(fig, f"{NAME}, round 03: which species are easy and which are hard?", "F1 on the test photos of each species")
    savefig(fig, "pvx3_09_species.png")
    for k in RUNS:
        p = pd.read_csv(path(k) / "test_per_class.csv")
        fact(f"{k} species: median {p.f1.median():.1f}; >80 {(p.f1 > 80).sum()}; <20 {(p.f1 < 20).sum()}; "
             f"=0 {(p.f1 == 0).sum()}")
    fact("easiest: " + ", ".join(f"{r.class_name} {r.f1:.1f}" for r in top.iloc[::-1].itertuples()))
    fact("hardest: " + ", ".join(f"{r.class_name} {r.f1:.1f}" for r in worst.itertuples()))

    pred = pd.read_csv(path(NEW) / "test_predictions.csv")
    names = dict(zip(pc.class_id, pc.class_name))
    sup = pc.set_index("class_id").support
    t = pred[pred.pred != pred.label].groupby(["label", "pred"]).size().sort_values(ascending=False).head(12)
    labs = [f"{names[a]} → {names[b]}" for a, b in t.index]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.barh(labs[::-1], list(t.values)[::-1], color="#08519c")
    for yv, ((a_, _), n) in enumerate(list(t.items())[::-1]):
        ax.text(n + 0.2, yv, f"{n} photos ({100 * n / sup[a_]:.0f} % of the species)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(t.values) * 1.6)
    ax.set_xlabel("test photos")
    ax.tick_params(axis="y", labelsize=8.5)
    grid(ax, "x")
    header(fig, f"{NAME}, round 03: most common mistakes", "true species → predicted species", top=0.88)
    savefig(fig, "pvx3_10_confusions.png")
    fact("confusions: " + "; ".join(f"{l} {n}" for l, n in zip(labs, t.values)))


# ------------------------------------------------------------------------------------------------------------
# 7. against the other models (best test of each)
# ------------------------------------------------------------------------------------------------------------
def fig_models():
    items = [(lab(k), row(k)["test_acc1"], col(k), 4.27) for k in RUNS]
    cmap = {"Plain ViT": "#08519c", "CNN small": "#74c476", "CNN large": "#238b45"}
    for nm, p in OTHERS.items():
        f = p / "test_metrics.json"
        if f.exists():
            r = json.loads(f.read_text())["row"]
            items.append((nm, r["test_acc1"], cmap[nm.split(" (")[0]], r.get("params_M", np.nan)))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = np.arange(len(items))
    ax.barh(y, [t[1] for t in items], color=[t[2] for t in items], height=0.62, edgecolor="white", linewidth=2)
    for yi, t in zip(y, items):
        ax.text(t[1] + 0.3, yi, f"{t[1]:.2f} %   ({t[3]:.2f} M params)", va="center", fontsize=9, color=INK,
                fontweight="bold" if t[0] == lab(NEW) else "normal")
    ax.set_yticks(y, [t[0].replace("Round", "PatchVision-X round", 1) if t[0].startswith("Round") else t[0]
                      for t in items], fontsize=9)
    ax.set_xlim(30, max(t[1] for t in items) + 9)
    ax.set_xlabel("test top-1, %")
    grid(ax, "x")
    header(fig, "Round 03 against every model's best run so far",
           "all trained from scratch on CUB-200-2011, seed 42, same 5,794 test photos", top=0.88)
    savefig(fig, "pvx3_11_against_other_models.png")
    fact("models: " + "; ".join(f"{t[0]} {t[1]:.2f} ({t[3]:.2f} M)" for t in items[::-1]))
    big = correct(OTHERS["CNN large (round 02 r8)"])
    r = mcnemar(correct(path(NEW)), big)
    fact(f"r8_03 vs CNN large r8: diff {r[0]:+.2f} n10 {r[1]} n01 {r[2]} p {r[3]:.1e}")


# ------------------------------------------------------------------------------------------------------------
# GIF: validation race
# ------------------------------------------------------------------------------------------------------------
def gif_race():
    keys = list(RUNS)
    sm = {k: hist(k).set_index("epoch").val_acc1.rolling(9, center=True, min_periods=1).mean() for k in keys}
    frames = list(range(5, 301, 5)) + [300] * 12
    fig, ax = plt.subplots(figsize=(10.5, 5))
    lines = {k: ax.plot([], [], color=col(k), lw=2.4)[0] for k in keys}
    tags = {k: ax.text(0, 0, "", fontsize=8.5, color=INK, va="center") for k in keys}
    marks = {k: ax.plot([], [], "s", color=col(k), ms=7)[0] for k in keys}
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 60)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation top-1, % (9-epoch smoothing)")
    grid(ax, "both")
    fig.tight_layout()

    def update(e):
        ax.set_title(f"{NAME}: round 01 vs round 02 vs round 03, epoch {e}/300", loc="left", fontsize=11.5)
        ends = []
        for k in keys:
            s = sm[k].loc[:e]
            lines[k].set_data(s.index, s.values)
            ends.append((s.values[-1], k, s.index[-1]))
        ends.sort()
        last = -99
        for v, k, ex in ends:
            yv = max(v, last + 2.2)
            last = yv
            marks[k].set_data([ex + 6], [yv])
            tags[k].set_position((ex + 11, yv))
            tags[k].set_text(f"{lab(k)}  {v:.1f}" + ("  (stopped)" if ex < e else ""))
        return []

    FuncAnimation(fig, update, frames=frames, blit=False).save(ANI / "pvx3_race.gif", writer=PillowWriter(fps=12),
                                                               dpi=85)
    plt.close(fig)
    print("wrote", ANI / "pvx3_race.gif")


# ------------------------------------------------------------------------------------------------------------
# tables + facts
# ------------------------------------------------------------------------------------------------------------
def tables():
    lines = ["| Run | Mixup/CutMix | Drop-path | Label smoothing | Weight decay | Best epoch | Val top-1 | Gap (pts) | "
             "**Test top-1** | Test top-5 | Test macro-F1 | Test ECE | Attention in box |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for k in RUNS:
        m = json.loads((path(k) / "test_metrics.json").read_text())
        r, cfg = m["row"], m["config"]
        b = "**" if k == NEW else ""
        mix = "on" if cfg["train"]["use_mixup_cutmix"] else "off"
        lines.append(f"| {b}{lab(k)}{b} | {mix} | {cfg['model']['drop_path']} | {cfg['train']['label_smoothing']} | "
                     f"{cfg['train']['weight_decay']} | {r['best_epoch']} | {r['val_acc1_at_best']:.2f} % | "
                     f"{r['overfit_gap_clean_minus_val']:.1f} | {b}{r['test_acc1']:.2f} %{b} | {r['test_acc5']:.2f} % | "
                     f"{r['test_macro_f1']:.2f} % | {r['test_ece']:.2f} % | {r['test_attn_in_box']:.2f} |")
        out.append({"run": k, "label": lab(k), "mixup_cutmix": mix, "drop_path": cfg["model"]["drop_path"],
                    "label_smoothing": cfg["train"]["label_smoothing"], "weight_decay": cfg["train"]["weight_decay"],
                    "aug": cfg["train"]["aug_tier"], "best_epoch": r["best_epoch"], "val_top1": r["val_acc1_at_best"],
                    "gap": r["overfit_gap_clean_minus_val"], "test_top1": r["test_acc1"], "test_top5": r["test_acc5"],
                    "test_f1": r["test_macro_f1"], "test_ece": r["test_ece"], "attn": r["test_attn_in_box"]})
        fact(f"{k} cfg: mix {mix} aug {cfg['train']['aug_tier']} dp {cfg['model']['drop_path']} "
             f"ls {cfg['train']['label_smoothing']} wd {cfg['train']['weight_decay']} "
             f"es {cfg['train']['early_stop_patience']}")
    (TAB / "patchvision_x_round03.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(out).to_csv(TAB / "patchvision_x_round03.csv", index=False)
    c = {k: correct(path(k)) for k in RUNS}
    sig = ["| Round 03 vs | Change, test top-1 (pts) | Only round 03 right | Only the other right | p (exact paired test) | "
           "Significant at 5 %? |", "|---|---|---|---|---|---|"]
    for k in ["e4", "r8_02", "full"]:
        dd, n10, n01, p = mcnemar(c[NEW], c[k])
        sig.append(f"| {lab(k)} | {dd:+.2f} | {n10} | {n01} | {p:.1e} | {'yes' if p < 0.05 else 'no'} |")
    (TAB / "patchvision_x_round03_significance.md").write_text("\n".join(sig) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n".join(sig))


def facts_mixing():
    n_mix = n_cut = 0
    lams = []
    with open(R03 / "train_log.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("[E"):
                continue
            m = re.search(r"(mixup|cutmix)\(lam=([0-9.]+)\)", line)
            if m:
                n_mix += m.group(1) == "mixup"
                n_cut += m.group(1) == "cutmix"
                lams.append(float(m.group(2)))
    fact(f"mixing steps: mixup {n_mix} cutmix {n_cut} total {n_mix + n_cut}; lam mean {np.mean(lams):.2f} "
         f"median {np.median(lams):.2f}")


if __name__ == "__main__":
    fig_overview()
    fig_paired()
    fig_curves()
    fig_gap()
    fig_ema()
    fig_attention()
    fig_calibration()
    fig_improvement("e4", "pvx3_08_did_it_improve.png")
    fig_improvement("r8_02", "pvx3_08b_vs_round02_r8.png")
    fig_species()
    fig_models()
    facts_mixing()
    tables()
    gif_race()
    (HERE / "docs" / "facts.txt").write_text("\n".join(FACTS) + "\n", encoding="utf-8")
