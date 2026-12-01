"""Figures, GIF and facts for the round 01 vs round 02 vs round 03 part of ViT_PatchVisionX/README.md.

Runs compared (all PatchVision-X, seed 42, the four extras on):
    round 01 `full`  (strong aug + Mixup/CutMix, early stopping)
    round 01 E4      (auto aug + Mixup/CutMix + drop-path 0.3, 300 epochs)
    round 02 r8      (auto aug, NO Mixup/CutMix, drop-path 0.4 + label smoothing 0.2 + weight decay 0.2, 300 epochs)
    round 03         (round 02 r8 with Mixup/CutMix back ON)
Reads only finished results. Writes docs/figures/y01 ... y11, docs/animations/y_race_three_rounds.gif and
docs/facts_03.txt. The round 01 vs round 02 figures (x01 ... x07) come from make_comparison.py and are not touched.

    python ViT_PatchVisionX/docs/make_comparison_03.py
"""
from __future__ import annotations

import json
import random
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parents[1]                       # ViT_PatchVisionX/
ROOT = HERE.parent
CUB = ROOT / "CUB_200_2011"
FIG, ANI = HERE / "docs" / "figures", HERE / "docs" / "animations"
for d in (FIG, ANI):
    d.mkdir(parents=True, exist_ok=True)

RUNS = {  # key: (short label, long label, folder, colour)
    "full": ("Round 01\n`full`", "round 01 `full`", HERE / "01_strongaug_mixup_cutmix/results/full/seed42", "#9e9e9e"),
    "e4": ("Round 01\nE4", "round 01 E4", HERE / "01_strongaug_mixup_cutmix/results/ovf5_dp0.3_autoaug/seed42",
           "#6a51a3"),
    "r02": ("Round 02\nr8", "round 02 r8", HERE / "02_autoaug_nomix_regularization/results/patchvision_x/r8_combined/seed42",
            "#4292c6"),
    "r03": ("Round 03\nr8 + mixing", "round 03",
            HERE / "03_autoaug_mixup_regularization/results/patchvision_x/r8_mixup_cutmix/seed42", "#c0392b"),
}
R02_R0 = HERE / "02_autoaug_nomix_regularization/results/patchvision_x/r0_reference/seed42"
OTHERS = {"CNN large": (ROOT / "CNN_Baseline/02_autoaug_nomix_regularization/results/cnn_large/r8_combined/seed42",
                        "#238b45"),
          "CNN small": (ROOT / "CNN_Baseline/02_autoaug_nomix_regularization/results/cnn_small/r8_combined/seed42",
                        "#74c476"),
          "Plain ViT": (ROOT / "Vision_Transformer/02_autoaug_nomix_regularization/results/vit_base/r8_combined/seed42",
                        "#08519c")}
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
GOOD, BAD = "#1a7f37", "#c0392b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11.5})
FACTS: list[str] = []


def fact(s):
    FACTS.append(s)
    print("  fact:", s)


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def header(fig, title, sub, top=0.88):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.93, sub, fontsize=9.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, top))


def grid(a, axis="y"):
    a.grid(axis=axis, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def load_dir(d):
    m = json.loads((d / "test_metrics.json").read_text())
    r = m["row"]
    preds = pd.read_csv(d / "test_predictions.csv").sort_values("image_id").reset_index(drop=True)
    return {"best_epoch": r["best_epoch"], "epochs": r["epochs_run"], "val": r["val_acc1_at_best"],
            "gap": r["overfit_gap_clean_minus_val"], "top1": r["test_acc1"], "top5": r["test_acc5"],
            "f1": r["test_macro_f1"], "ece": r["test_ece"], "attn": r["test_attn_in_box"], "cfg": m["config"],
            "min": r["train_time_s"] / 60, "spe": r["sec_per_epoch"], "params": r.get("params_M"),
            "hist": pd.read_csv(d / "history.csv"), "preds": preds, "pc": pd.read_csv(d / "test_per_class.csv"),
            "rel": pd.read_csv(d / "test_reliability.csv"), "conf": 100 * preds.confidence.mean()}


def ok(r):
    return (r["preds"].pred == r["preds"].label).values


def mcnemar(a, b):
    ca, cb = ok(a), ok(b)
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n, k = n10 + n01, min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return (ca.mean() - cb.mean()) * 100, n10, n01, p


def ptxt(p):
    return f"p = {p:.2g}" if p >= 1e-4 else "p < 0.0001"


def short(k):
    return RUNS[k][0]


def col(k):
    return RUNS[k][3]


# ------------------------------------------------------------------------------------------------------------
# y01: the journey of the best score
# ------------------------------------------------------------------------------------------------------------
def fig_journey(D):
    keys = list(RUNS)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(keys))
    v = [D[k]["top1"] for k in keys]
    ax.plot(x, v, color="#cccccc", lw=2, zorder=1)
    for xi, k, vi in zip(x, keys, v):
        ax.scatter(xi, vi, s=520, color=col(k), edgecolor="white", linewidth=3, zorder=3)
        ax.text(xi, vi + 0.9, f"{vi:.2f} %", ha="center", fontsize=13, fontweight="bold", color=INK)
    notes = ["strong photo changes\n+ photo mixing", "gentler photo changes\n+ more drop-path\n+ photo mixing",
             "NO photo mixing\n+ 3 stronger\nregularizers", "photo mixing back ON\n+ 3 stronger\nregularizers"]
    for xi, n in zip(x, notes):
        ax.text(xi, 41.2, n, ha="center", va="top", fontsize=9, color=MUTED)
    for i in range(1, len(keys)):
        d, n10, n01, p = mcnemar(D[keys[i]], D[keys[i - 1]])
        ax.annotate(f"{d:+.2f}", xy=(i - 0.5, (v[i] + v[i - 1]) / 2 - 1.4), ha="center", fontsize=11,
                    fontweight="bold", color=GOOD if d > 0 else BAD)
    ax.set_xticks(x, [short(k) for k in keys], fontsize=10.5)
    ax.set_ylim(36, 58)
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylabel("test top-1, % (5,794 new photos)")
    grid(ax)
    header(fig, "PatchVision-X: how the score moved, round by round",
           "Each dot = one training recipe. Green/red number = change from the dot on its left. Higher = better.",
           top=0.9)
    savefig(fig, "y01_score_journey.png")


# ------------------------------------------------------------------------------------------------------------
# y02: six measures, four runs
# ------------------------------------------------------------------------------------------------------------
def fig_six(D):
    meas = [("top1", "Test top-1, %", True, "{:.2f}"), ("top5", "Test top-5, %", True, "{:.1f}"),
            ("f1", "Test macro-F1, %", True, "{:.1f}"), ("gap", "Memorizing gap, points", False, "{:.1f}"),
            ("ece", "Confidence error (ECE), %", False, "{:.1f}"), ("attn", "Looks at the bird (share)", True, "{:.2f}")]
    keys = list(RUNS)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    for a, (k, t, up, fmt) in zip(ax.flat, meas):
        vals = [D[r][k] for r in keys]
        best = max(vals) if up else min(vals)
        for j, r in enumerate(keys):
            a.bar(j, vals[j], 0.68, color=col(r), edgecolor="white")
            a.text(j, vals[j] * 1.015, fmt.format(vals[j]), ha="center", va="bottom", fontsize=12,
                   fontweight="bold" if vals[j] == best else "normal")
        a.set_xticks(range(len(keys)), [short(r) for r in keys], fontsize=10)
        a.set_title(t + ("  (higher = better)" if up else "  (lower = better)"), fontsize=12, loc="left")
        a.set_ylim(0, max(vals) * 1.18)
        grid(a)
    header(fig, "PatchVision-X: all three rounds on six measures (same 5,794 test photos)",
           "Bold number = best of the four. Grey = round 01 `full`, purple = round 01 E4, blue = round 02 r8, "
           "red = round 03.", top=0.92)
    savefig(fig, "y02_six_measures.png")


# ------------------------------------------------------------------------------------------------------------
# y03: the recipe as a picture (what was switched on)
# ------------------------------------------------------------------------------------------------------------
def fig_recipe(D):
    keys = list(RUNS)
    rows = [("Photo changes", lambda c: "strong (many)" if c["train"]["aug_tier"] == "strong" else "auto (one)", None),
            ("Photo mixing\n(Mixup/CutMix)", lambda c: "ON" if c["train"]["use_mixup_cutmix"] else "OFF", None),
            ("Drop-path", lambda c: f"{c['model']['drop_path']}", (0.1, 0.4)),
            ("Label smoothing", lambda c: f"{c['train']['label_smoothing']}", (0.1, 0.2)),
            ("Weight decay", lambda c: f"{c['train']['weight_decay']}", (0.05, 0.2)),
            ("Early stopping", lambda c: "yes" if c["train"]["early_stop_patience"] else "no (300 epochs)", None),
            ("4 extras\n(box loss, flip, box crop, EMA)", lambda c: "ON", None)]
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, f, rng) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.text(-0.1, y, name, ha="right", va="center", fontsize=10, color=INK)
        for j, k in enumerate(keys):
            txt = f(D[k]["cfg"])
            if rng:
                s = (float(txt) - rng[0]) / (rng[1] - rng[0])
                fc = plt.cm.Oranges(0.15 + 0.6 * s)
            elif txt == "OFF":
                fc = "#f2f2f2"
            elif txt in ("ON",):
                fc = "#c7e9c0"
            else:
                fc = "#ffffff"
            ax.add_patch(Rectangle((j + 0.04, y - 0.42), 0.92, 0.84, fc=fc, ec="#dddddd", lw=1))
            ax.text(j + 0.5, y, txt, ha="center", va="center", fontsize=10.5,
                    fontweight="bold" if txt in ("ON", "OFF") else "normal", color=BAD if txt == "OFF" else INK)
    for j, k in enumerate(keys):
        ax.text(j + 0.5, len(rows) - 0.3, short(k), ha="center", va="bottom", fontsize=11, fontweight="bold",
                color=col(k))
        ax.text(j + 0.5, -0.75, f"test {D[k]['top1']:.2f} %", ha="center", va="top", fontsize=11, fontweight="bold",
                color=col(k))
    ax.set_xlim(-2.6, len(keys))
    ax.set_ylim(-1.3, len(rows) + 0.6)
    ax.axis("off")
    header(fig, "The four training recipes side by side",
           "Darker orange = stronger setting. The model itself is the same in every column.", top=0.92)
    savefig(fig, "y03_recipes.png")


# ------------------------------------------------------------------------------------------------------------
# y04: the photo-mixing effect, measured twice
# ------------------------------------------------------------------------------------------------------------
def fig_mixing(D):
    r0 = load_dir(R02_R0)
    pairs = [("Mixing taken AWAY\n(round 01 `full` → round 02 r0)", r0, D["full"], "#9e9e9e", "#4292c6"),
             ("Mixing put BACK\n(round 02 r8 → round 03)", D["r03"], D["r02"], "#4292c6", "#c0392b")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for a, (t, new, old, cold, cnew) in zip(ax, pairs):
        d, n10, n01, p = mcnemar(new, old)
        a.bar([0, 1], [old["top1"], new["top1"]], 0.55, color=[cold, cnew], edgecolor="white")
        for xi, vv in zip([0, 1], [old["top1"], new["top1"]]):
            a.text(xi, vv + 0.5, f"{vv:.2f} %", ha="center", fontsize=12, fontweight="bold")
        top = max(old["top1"], new["top1"])
        a.annotate("", xy=(0.75, top + 3.5), xytext=(0.25, top + 3.5),
                   arrowprops=dict(arrowstyle="->", color=GOOD if d > 0 else BAD, lw=2.5))
        a.text(0.5, top + 5.0, f"{d:+.2f} points\n{ptxt(p)}", ha="center", fontsize=11,
               fontweight="bold", color=GOOD if d > 0 else BAD)
        a.set_xticks([0, 1], ["with mixing" if "AWAY" in t else "without mixing",
                              "without mixing" if "AWAY" in t else "with mixing"], fontsize=10)
        a.set_ylim(30, 66)
        a.set_ylabel("test top-1, %")
        a.set_title(t, loc="left", fontsize=11)
        grid(a)
        fact(f"mixing {'away' if 'AWAY' in t else 'back'}: {old['top1']:.2f} -> {new['top1']:.2f}, {d:+.2f}, "
             f"{n10}/{n01}, p={p:.2g}")
    header(fig, "Photo mixing (Mixup/CutMix) is the biggest single ingredient for PatchVision-X",
           "Measured twice, in opposite directions. Left: photo changes and stopping also changed at the same time. "
           "Right: ONLY mixing changed. Both times, with mixing is clearly better.", top=0.86)
    savefig(fig, "y04_photo_mixing_effect.png")


# ------------------------------------------------------------------------------------------------------------
# y05: what the model sees in round 03 (real pipeline)
# ------------------------------------------------------------------------------------------------------------
def fig_photos():
    import torch
    sys.path.insert(0, str(ROOT / "Vision_Transformer"))
    from patchvision.data import CUBDataset, MixupCutmix, build_transforms, load_bboxes
    mean = [0.4859701097011566, 0.49921685457229614, 0.43137678503990173]
    std = [0.22647330164909363, 0.2219720035791397, 0.2609000504016876]
    csv = ROOT / "DataPreprocessing_Results" / "train.csv"
    bb = load_bboxes(CUB / "bounding_boxes.txt")
    train = pd.read_csv(csv)
    ib = int(np.where(train.class_name.values == "Painted Bunting")[0][0])
    ij = int(np.where(train.class_name.values == "Blue Jay")[0][0])
    plain = CUBDataset(csv, build_transforms("auto", 224, mean, std, False), bb, CUB)
    auto = CUBDataset(csv, build_transforms("auto", 224, mean, std, True), bb, CUB, train=True, box_crop_prob=0.3)

    def show(a, t, m, title, c=INK):
        s, mu = torch.tensor(std)[:, None, None], torch.tensor(mean)[:, None, None]
        a.imshow((t.float() * s + mu).clamp(0, 1).permute(1, 2, 0).numpy())
        a.contour(m[0].numpy(), levels=[0.5], colors="#2ecc71", linewidths=1.4)
        a.set_title(title, fontsize=11.5, color=c)
        a.axis("off")

    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    views = [auto[ib] for _ in range(3)]
    fig, ax = plt.subplots(2, 3, figsize=(13, 10))
    ax = ax.ravel()
    x0, m0, _, _ = plain[ib]
    show(ax[0], x0, m0, "original photo")
    for i, (x, m, _, _) in enumerate(views):
        show(ax[i + 1], x, m, f"auto change {i + 1}")
    xb, mb, _, _ = views[0]
    xj, mj, _, _ = auto[ij]
    for j, pc in enumerate((0.0, 1.0)):
        np.random.seed(11 if pc == 0 else 5)
        x, _, m, info = MixupCutmix(200, 0.2, 1.0, pc, 0.1)(torch.stack([xb, xj]), torch.tensor([0, 1]),
                                                             torch.stack([mb, mj]))
        lam = info["lam"]
        show(ax[4 + j], x[0], m[0], f"+ {'Mixup' if info['type'] == 'mixup' else 'CutMix'} with a Blue Jay\n"
             f"answer: {lam * 100:.0f} % bunting / {100 - lam * 100:.0f} % jay", c=BAD)
    header(fig, "Round 03: what the model is shown during training",
           "One gentle random change per photo (as in round 02), THEN mixed with another photo of the batch "
           "(as in round 01).\nGreen outline = bird box, used only by the box loss.", top=0.9)
    fig.subplots_adjust(hspace=0.28)
    savefig(fig, "y05_round03_training_photos.png")


# ------------------------------------------------------------------------------------------------------------
# y06: training curves
# ------------------------------------------------------------------------------------------------------------
def fig_curves(D):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    ax = ax.ravel()
    for k in RUNS:
        h = D[k]["hist"].set_index("epoch")
        lw = 2.6 if k == "r03" else 1.7
        ax[0].plot(h.index, h.val_acc1.rolling(7, center=True, min_periods=1).mean(), color=col(k), lw=lw,
                   label=RUNS[k][1])
        cl = h.clean_acc1.dropna()
        ax[1].plot(cl.index, cl.values, color=col(k), lw=lw)
        g = (cl - h.val_acc1.loc[cl.index]).dropna()
        ax[2].plot(g.index, g.values, color=col(k), lw=lw)
        ax[3].plot(h.index, h.val_attn_in_box.rolling(5, center=True, min_periods=1).mean(), color=col(k), lw=lw)
        be = D[k]["best_epoch"]
        ax[0].plot(be, h.val_acc1.loc[be], "o", color=col(k), ms=7, mec="white", zorder=5)
    for a, t, yl in zip(ax, ("Score on NEW photos (validation)\ndot = chosen epoch",
                             "Score on TRAINING photos\n(how much it memorizes)",
                             "Memorizing gap\n(training minus new photos)", "Share of attention on the bird"),
                        ("top-1, %", "top-1, %", "points", "share")):
        a.set_title(t, loc="left", fontsize=12)
        a.set_xlabel("epoch")
        a.set_ylabel(yl)
        a.set_xlim(0, 300)
        grid(a, "both")
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    ax[3].set_ylim(0.3, 0.8)
    header(fig, "How training went in each round",
           "Thick red = round 03. Round 01 `full` stopped early at epoch 213; the others ran all 300 epochs.", top=0.92)
    savefig(fig, "y06_training_curves.png")
    for k in RUNS:
        h = D[k]["hist"]
        cl = h.set_index("epoch").clean_acc1.dropna()
        fact(f"{k}: clean>=99 first @ {int(cl[cl >= 99].index.min())}, last gap {cl.iloc[-1] - h.val_acc1.iloc[-1]:.1f}, "
             f"peak attn {h.val_attn_in_box.max():.3f} @ {int(h.loc[h.val_attn_in_box.idxmax(), 'epoch'])}, "
             f"last attn {h.val_attn_in_box.iloc[-1]:.3f}; val@100 {h.set_index('epoch').val_acc1.get(100, np.nan):.2f}")


# ------------------------------------------------------------------------------------------------------------
# y07: confidence (says vs right)
# ------------------------------------------------------------------------------------------------------------
def fig_conf(D):
    keys = list(RUNS)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1.2, 1]})
    a = ax[0]
    x = np.arange(len(keys))
    a.bar(x - 0.19, [D[k]["top1"] for k in keys], 0.36, color=[col(k) for k in keys], label="how often it is right")
    a.bar(x + 0.19, [D[k]["conf"] for k in keys], 0.36, color="white", edgecolor=[col(k) for k in keys], hatch="//",
          lw=1.5, label="how sure it says it is")
    for xi, k in zip(x, keys):
        a.text(xi - 0.19, D[k]["top1"] + 0.6, f"{D[k]['top1']:.1f}", ha="center", fontsize=9.5, fontweight="bold")
        a.text(xi + 0.19, D[k]["conf"] + 0.6, f"{D[k]['conf']:.1f}", ha="center", fontsize=9.5, color=MUTED)
        a.text(xi, max(D[k]["top1"], D[k]["conf"]) + 6.5, f"right {D[k]['top1'] - D[k]['conf']:.1f} pts\nmore than it says",
               ha="center", fontsize=8.5, color=col(k), fontweight="bold")
        fact(f"{k}: says {D[k]['conf']:.1f}, right {D[k]['top1']:.2f}, ece {D[k]['ece']:.2f}")
    a.set_xticks(x, [short(k) for k in keys], fontsize=9)
    a.set_ylim(0, 78)
    a.set_ylabel("%")
    a.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    a.set_title("Right vs sure: every run is right MORE often than it says", loc="left", fontsize=10.5)
    grid(a)
    a = ax[1]
    a.plot([0, 100], [0, 100], color="#999999", lw=1, ls=":")
    for k in keys:
        rel = D[k]["rel"][D[k]["rel"].fraction > 0.003]
        a.plot(rel.confidence * 100, rel.accuracy * 100, "-o", ms=4, color=col(k), lw=2.4 if k == "r03" else 1.6,
               label=RUNS[k][1])
    a.text(62, 30, "below the line =\ntoo sure", color=MUTED, fontsize=9)
    a.text(5, 82, "above the line =\nnot sure enough", color=MUTED, fontsize=9)
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.set_xlabel("how sure it says it is, %")
    a.set_ylabel("how often it is right, %")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    a.set_title("Dotted line = perfectly honest", loc="left", fontsize=10.5)
    grid(a, "both")
    header(fig, "Are the confidence numbers honest?",
           "All four runs are UNDER-confident. Round 03 is the most accurate and the least sure, so its gap is the "
           "biggest.", top=0.86)
    savefig(fig, "y07_confidence.png")


# ------------------------------------------------------------------------------------------------------------
# y08: species, round 03 vs E4 and vs round 02 r8
# ------------------------------------------------------------------------------------------------------------
def fig_species(D):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.6))
    names = D["r03"]["pc"].class_name.values
    for a, ref in zip(ax, ("e4", "r02")):
        f1, f2 = D[ref]["pc"].f1.values, D["r03"]["pc"].f1.values
        d = f2 - f1
        up, dn, eq = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((abs(d) <= 1e-9).sum())
        a.scatter(f1, f2, s=26, c=np.where(d > 0, col("r03"), "#b0b0b0"), edgecolor="white", lw=0.5)
        a.plot([0, 100], [0, 100], color="#999999", lw=1, ls=":")
        order = list(np.argsort(d)[::-1][:3]) + list(np.argsort(d)[:3])
        for (tx, ty), i in zip([(3, 95), (3, 89), (3, 83), (55, 14), (55, 8), (55, 2)], order):
            a.annotate(f"{names[i]} ({d[i]:+.0f})", (f1[i], f2[i]), xytext=(tx, ty), fontsize=8, color=INK,
                       arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
        a.set_xlim(0, 100)
        a.set_ylim(0, 100)
        a.set_xlabel(f"{RUNS[ref][1]}: score per species (F1), %")
        a.set_ylabel("round 03: score per species (F1), %")
        a.set_title(f"vs {RUNS[ref][1]}: {up} species better, {dn} worse, {eq} same", loc="left", fontsize=10.5)
        grid(a, "both")
        fact(f"species r03 vs {ref}: up {up} down {dn} same {eq} median {np.median(d):+.2f}")
    header(fig, "Which species got better in round 03? Each dot = one of the 200 bird species",
           "Red dot above the line = better in round 03. Only 30 test photos per species, so single species jump "
           "around; the counts are what matter.", top=0.87)
    savefig(fig, "y08_species.png")


# ------------------------------------------------------------------------------------------------------------
# y09: photos fixed and broken by round 03 vs E4
# ------------------------------------------------------------------------------------------------------------
def fig_fixed(D):
    from PIL import Image
    test = pd.read_csv(ROOT / "DataPreprocessing_Results" / "test.csv").set_index("image_id")
    names = D["r03"]["pc"].set_index("class_id").class_name.to_dict()
    p1, p2 = D["e4"]["preds"], D["r03"]["preds"]
    ok1, ok2 = ok(D["e4"]), ok(D["r03"])
    ids, lab = p1.image_id.values, p1.label.values
    fixed, broke = np.where(~ok1 & ok2)[0], np.where(ok1 & ~ok2)[0]
    pick = list(fixed[np.linspace(0, len(fixed) - 1, 8).astype(int)]) + \
        list(broke[np.linspace(0, len(broke) - 1, 4).astype(int)])
    fig, axes = plt.subplots(3, 4, figsize=(14, 13.5))
    for n, (a, i) in enumerate(zip(axes.ravel(), pick)):
        fp = str(test.loc[ids[i], "filepath"]).replace("\\", "/").split("CUB_200_2011/", 1)[1]
        im = Image.open(CUB / fp).convert("RGB")
        w, h = im.size
        k = min(w, h)
        a.imshow(im.crop(((w - k) // 2, (h - k) // 2, (w + k) // 2, (h + k) // 2)).resize((300, 300)))
        a.axis("off")
        good = n < 8
        a.set_title(("FIXED  " if good else "BROKEN  ") + names[lab[i]][:24], fontsize=9, fontweight="bold",
                    color=GOOD if good else BAD)
        a.text(0, -0.05, f"E4 said: {names[p1.pred.values[i]][:28]}", transform=a.transAxes, fontsize=8,
               va="top", color=BAD if good else GOOD)
        a.text(0, -0.15, f"round 03 says: {names[p2.pred.values[i]][:26]}", transform=a.transAxes, fontsize=8,
               va="top", color=GOOD if good else BAD)
    fig.suptitle(f"Round 03 vs round 01 E4: {len(fixed)} test photos fixed, {len(broke)} broken",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.955, "Top two rows: 8 FIXED photos. Bottom row: 4 BROKEN photos. Spread evenly through each "
             "list (not hand-picked).", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(hspace=0.32)
    savefig(fig, "y09_photos_fixed_and_broken.png")
    fact(f"r03 vs e4 photos: fixed {len(fixed)} broken {len(broke)} both right {int((ok1 & ok2).sum())} "
         f"both wrong {int((~ok1 & ~ok2).sum())}")


# ------------------------------------------------------------------------------------------------------------
# y10: 100 squares = the test set; how many does each run get right?
# ------------------------------------------------------------------------------------------------------------
def fig_waffle(D):
    keys = list(RUNS)
    fig, ax = plt.subplots(2, 2, figsize=(10, 11))
    for a, k in zip(ax.flat, keys):
        n = int(round(D[k]["top1"]))
        for i in range(100):
            r, c = divmod(i, 10)
            a.add_patch(Rectangle((c, 9 - r), 0.86, 0.86, fc=col(k) if i < n else "#eeeeee", ec="none"))
        a.set_xlim(-0.2, 10)
        a.set_ylim(-0.2, 10)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"{RUNS[k][1]}\n{D[k]['top1']:.1f} of every 100 photos right", fontsize=11, color=INK,
                    fontweight="bold")
    header(fig, "Out of 100 new bird photos, how many are named right?",
           "Coloured square = right, grey = wrong (rounded to a whole photo).\n200 species, so pure guessing "
           "would get 0.5 of 100.", top=0.9)
    fig.subplots_adjust(hspace=0.22)
    savefig(fig, "y10_out_of_100_photos.png")


# ------------------------------------------------------------------------------------------------------------
# y11: against every other model's best
# ------------------------------------------------------------------------------------------------------------
def fig_models(D):
    items = [(RUNS[k][1].replace("round", "PatchVision-X round", 1), D[k]["top1"], col(k), 4.27) for k in RUNS]
    oth = {}
    for nm, (p, c) in OTHERS.items():
        if (p / "test_metrics.json").exists():
            r = load_dir(p)
            oth[nm] = r
            items.append((f"{nm} (best, round 02)", r["top1"], c, r["params"]))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(12, 5))
    y = np.arange(len(items))
    ax.barh(y, [t[1] for t in items], color=[t[2] for t in items], height=0.62, edgecolor="white")
    for yi, t in zip(y, items):
        ax.text(t[1] + 0.3, yi, f"{t[1]:.2f} %   (model size {t[3]:.1f} M)", va="center", fontsize=9.5,
                fontweight="bold" if "round 03" in t[0] else "normal")
    ax.set_yticks(y, [t[0] for t in items], fontsize=9.5)
    ax.set_xlim(30, 64)
    ax.set_xlabel("test top-1, %")
    grid(ax, "x")
    header(fig, "Round 03 against every model's best so far",
           "All trained from zero on the same bird photos (no pretrained weights), seed 42.", top=0.87)
    savefig(fig, "y11_against_other_models.png")
    if "CNN large" in oth:
        d, n10, n01, p = mcnemar(D["r03"], oth["CNN large"])
        fact(f"r03 vs CNN large: {d:+.2f}, {n10}/{n01}, p={p:.2g}")


# ------------------------------------------------------------------------------------------------------------
# GIF: the race of the four runs
# ------------------------------------------------------------------------------------------------------------
def gif_race(D):
    series = []
    for k in RUNS:
        h = D[k]["hist"].set_index("epoch")
        series.append((RUNS[k][1], col(k), 2.8 if k == "r03" else 1.9,
                       h.val_acc1.rolling(9, center=True, min_periods=1).mean(), h.clean_acc1.dropna()))
    frames = list(range(4, 301, 4)) + [300] * 14
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for a, t, yl in zip(ax, ("Score on NEW photos", "Score on TRAINING photos (memorizing)"), (62, 105)):
        a.set_xlim(0, 300)
        a.set_ylim(0, yl)
        a.set_title(t, loc="left", fontsize=11)
        a.set_xlabel("epoch")
        a.set_ylabel("top-1, %")
        grid(a, "both")
    arts = []
    for lab, c, lw, v, cl in series:
        l1, = ax[0].plot([], [], color=c, lw=lw, label=lab)
        l2, = ax[1].plot([], [], color=c, lw=lw)
        arts.append((v, cl, l1, l2))
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    ttl = fig.suptitle("", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    def update(e):
        for v, cl, l1, l2 in arts:
            vv, cc = v.loc[:e], cl.loc[:e]
            l1.set_data(vv.index, vv.values)
            l2.set_data(cc.index, cc.values)
        ttl.set_text(f"PatchVision-X, three rounds: epoch {e}/300")
        return []

    FuncAnimation(fig, update, frames=frames, blit=False).save(ANI / "y_race_three_rounds.gif",
                                                               writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)
    print("wrote", ANI / "y_race_three_rounds.gif")


def main():
    D = {k: load_dir(RUNS[k][2]) for k in RUNS}
    for k in RUNS:
        r = D[k]
        fact(f"{k}: val {r['val']:.2f} test {r['top1']:.2f} top5 {r['top5']:.2f} f1 {r['f1']:.2f} gap {r['gap']:.1f} "
             f"ece {r['ece']:.2f} attn {r['attn']:.3f} best_ep {r['best_epoch']}/{r['epochs']} {r['min']:.0f} min")
    keys = list(RUNS)
    for i in range(len(keys)):
        for j in range(i):
            d, n10, n01, p = mcnemar(D[keys[i]], D[keys[j]])
            fact(f"{keys[i]} vs {keys[j]}: {d:+.2f}, {n10}/{n01}, p={p:.2g}")
    fig_journey(D)
    fig_six(D)
    fig_recipe(D)
    fig_mixing(D)
    fig_photos()
    fig_curves(D)
    fig_conf(D)
    fig_species(D)
    fig_fixed(D)
    fig_waffle(D)
    fig_models(D)
    gif_race(D)
    (HERE / "docs" / "facts_03.txt").write_text("\n".join(FACTS) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
