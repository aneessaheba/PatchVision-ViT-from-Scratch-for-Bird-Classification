"""Figures, animation and tables for ViT_PatchVisionX/04_self_supervised_learning/README.md (PatchVision-X only).

    python docs/analyze_features.py        (once, inference only: writes docs/tables/feature_check.csv)
    python docs/make_figures.py            (from inside ViT_PatchVisionX/04_self_supervised_learning/)

Reads step 1 (results/ssl_dino/seed42/), step 2 (results/patchvision_x/r8_mixup_cutmix_dino/seed42/) and compares the
round-04 model with round 03 (../03_autoaug_mixup_regularization/), round 01 E4 and round 01 `full`, and, for the
cross-model figure, the final round-02 runs of the plain ViT and the CNNs. Writes docs/figures/*.png,
docs/animations/*.gif, docs/tables/*.md and docs/facts.txt.
"""
from __future__ import annotations

import json
import re
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = Path(__file__).resolve().parents[1]                       # ViT_PatchVisionX/04_self_supervised_learning/
REPO = HERE.parents[1]
PVX = HERE.parent
SSL_DIR = HERE / "results" / "ssl_dino" / "seed42"
R04 = HERE / "results" / "patchvision_x" / "r8_mixup_cutmix_dino" / "seed42"
R03 = PVX / "03_autoaug_mixup_regularization" / "results" / "patchvision_x" / "r8_mixup_cutmix" / "seed42"
RUNS = {  # key: (label, folder, colour)
    "full": ("Round 01 `full`", PVX / "01_strongaug_mixup_cutmix" / "results" / "full" / "seed42", "#bdbdbd"),
    "e4": ("Round 01 E4", PVX / "01_strongaug_mixup_cutmix" / "results" / "ovf5_dp0.3_autoaug" / "seed42", "#6a51a3"),
    "r03": ("Round 03 (random start)", R03, "#c0392b"),
    "r04": ("Round 04 (DINO start)", R04, "#1b7f6b"),
}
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
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 12})
NAME = "PatchVision-X (4.27 M)"
NEW, OLD = "r04", "r03"
MAX_ENT = float(np.log(4096))
FACTS: list[str] = []


def fact(s):
    FACTS.append(s)
    print(s)


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def header(fig, title, sub, top=0.9):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, top + 0.02, sub, fontsize=10, color=MUTED, ha="left")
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


def short(k):
    return (lab(k).replace("Round 0", "R0").replace(" (", "\n(").replace(" `", "\n`").replace(" E4", "\nE4"))


# ------------------------------------------------------------------------------------------------------------
# 1. overview
# ------------------------------------------------------------------------------------------------------------
def fig_overview():
    keys = list(RUNS)
    rows = {k: row(k) for k in keys}
    panels = [("Test top-1, %", "test_acc1", "{:.2f}", 0), ("Test top-5, %", "test_acc5", "{:.1f}", 0),
              ("Test macro-F1, %", "test_macro_f1", "{:.1f}", 0),
              ("Memorizing gap, points (lower = better)", "overfit_gap_clean_minus_val", "{:.1f}", 0),
              ("Calibration error ECE, % (lower = better)", "test_ece", "{:.1f}", 0),
              ("Attention inside the bird box", "test_attn_in_box", "{:.2f}", 0.3)]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    x = np.arange(len(keys))
    for a, (title, key, fmt, lo) in zip(ax.flat, panels):
        v = [rows[k][key] for k in keys]
        a.bar(x, v, color=[col(k) for k in keys], width=0.64, edgecolor="white", linewidth=2)
        for xi, vi, k in zip(x, v, keys):
            a.text(xi, vi + (max(v) - lo) * 0.015, fmt.format(vi), ha="center", va="bottom", fontsize=10, color=INK,
                   fontweight="bold" if k == NEW else "normal")
        a.set_xticks(x, [short(k) for k in keys], fontsize=8.5)
        a.set_ylim(lo, max(v) + (max(v) - lo) * 0.16)
        a.set_title(title, loc="left", fontsize=11)
        grid(a, "y")
    header(fig, f"{NAME}: round 04 (DINO start) against the earlier best runs",
           "one seed (42), 5,794 test photos. Round 04 = round 03's recipe, but the network starts from "
           "self-supervised DINO weights", top=0.92)
    savefig(fig, "pvx4_01_overview.png")
    for k in keys:
        r = rows[k]
        fact(f"{k}: val {r['val_acc1_at_best']:.2f} test {r['test_acc1']:.2f} top5 {r['test_acc5']:.2f} "
             f"f1 {r['test_macro_f1']:.2f} gap {r['overfit_gap_clean_minus_val']:.1f} ece {r['test_ece']:.2f} "
             f"attn {r['test_attn_in_box']:.3f} best_ep {r['best_epoch']} epochs {r['epochs_run']} "
             f"{r['train_time_s'] / 60:.0f} min {r['sec_per_epoch']:.1f} s/ep conf {mean_conf(k):.1f} "
             f"latency {r.get('latency_ms_bs1', float('nan')):.1f}")


# ------------------------------------------------------------------------------------------------------------
# 2. what DINO sees: the six views of one photo
# ------------------------------------------------------------------------------------------------------------
def fig_views():
    sys.path.insert(0, str(HERE))
    import torch
    from PIL import Image
    from ssl_pretrain import MultiView, CUBImages, ROOT
    from pvx.config import SSL
    from patchvision.config import PathsConfig
    from patchvision.data import load_data_info

    info = load_data_info(PathsConfig(root=str(ROOT)))
    ds = CUBImages(info.train_csv, info.cub_root, lambda im: im)
    mv = MultiView(SSL, info.mean, info.std)
    mean, std = torch.tensor(info.mean)[:, None, None], torch.tensor(info.std)[:, None, None]
    torch.manual_seed(3)
    picks = [7, 2100]
    fig, ax = plt.subplots(2 * len(picks), 4, figsize=(12, 13.5))
    names = ["original photo", "large view 1 (blur)", "large view 2 (may be solarized)", "",
             "small view 1", "small view 2", "small view 3", "small view 4"]
    for r, i in enumerate(picks):
        img = Image.open(ds.paths[i]).convert("RGB")
        views = mv(img)
        pics = [np.asarray(img.resize((224, 224)))] + \
               [(v * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() for v in views[:2]] + [None] + \
               [(v * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() for v in views[2:]]
        for j, pic in enumerate(pics):
            a = ax[2 * r + j // 4, j % 4]
            a.set_xticks([])
            a.set_yticks([])
            if pic is None:
                a.axis("off")
                continue
            a.imshow(pic)
            a.set_title(f"photo {r + 1}: {names[j]}", fontsize=10.5)
            for s in a.spines.values():
                s.set_visible(True)
                s.set_color("#999999" if j == 0 else ("#1b7f6b" if j < 4 else "#e67e22"))
                s.set_linewidth(4)
    header(fig, "Step 1 input: six random views of the same training photo",
           "grey = the photo, green = 2 large views (32-100 % of the photo; the teacher sees these),\n"
           "orange = 4 small views (5-32 %; only the student). All resized to 224 x 224. No label is used.",
           top=0.93)
    savefig(fig, "pvx4_02_dino_views.png")


# ------------------------------------------------------------------------------------------------------------
# 3. how step 1 (DINO) went
# ------------------------------------------------------------------------------------------------------------
def step_log():
    rows = []
    pat = re.compile(r"\[E(\d+)/\d+ \| S(\d+)/\d+ \| g(\d+)\] DINO loss ([0-9.]+) \| teacher entropy ([0-9.]+)")
    with open(SSL_DIR / "train_log.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                rows.append((int(m.group(1)), int(m.group(3)), float(m.group(4)), float(m.group(5))))
    return pd.DataFrame(rows, columns=["epoch", "step", "loss", "entropy"])


def fig_dino():
    h = pd.read_csv(SSL_DIR / "history.csv")
    st = step_log()
    fc = pd.read_csv(TAB / "feature_check.csv").set_index("backbone")
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.6))
    a = ax[0, 0]
    a.plot(h.epoch, h.teacher_entropy, color="#1b7f6b", lw=2.2, label="teacher's answer spread (entropy)")
    a.axhline(MAX_ENT, color="#c0392b", lw=1.3, ls="--")
    a.text(300, MAX_ENT + 0.03, f"completely flat answer = {MAX_ENT:.2f}", ha="right", va="bottom", fontsize=9.5,
           color="#c0392b")
    a.axhline(st.entropy.iloc[0], color=MUTED, lw=1, ls=":")
    a.text(300, st.entropy.iloc[0] - 0.05, f"first step: {st.entropy.iloc[0]:.2f}", ha="right", va="top", fontsize=9,
           color=MUTED)
    a.set_ylim(6.9, 8.5)
    a.set_title("Teacher's answer: almost flat all the time", loc="left")
    a.set_xlabel("epoch")
    a.set_ylabel("entropy (higher = flatter)")
    grid(a, "both")
    a = ax[0, 1]
    first = st[st.step <= 84 * 3]
    a.plot(first.step, first.entropy, color="#1b7f6b", lw=1.2)
    a.axhline(MAX_ENT, color="#c0392b", lw=1.3, ls="--")
    for e in (1, 2):
        a.axvline(84 * e, color=GRID, lw=1)
        a.text(84 * e + 2, 7.0, f"end of epoch {e}", fontsize=8.5, color=MUTED)
    a.set_ylim(6.9, 8.5)
    a.set_title("It went flat in the first 20 steps", loc="left")
    a.set_xlabel("training step (first 3 epochs = 252 steps)")
    a.set_ylabel("entropy")
    grid(a, "both")
    a = ax[1, 0]
    k = h.dropna(subset=["knn_top1"])
    a.plot(k.epoch, k.knn_top1, "-o", color="#1b7f6b", lw=2, ms=4.5, label="DINO features")
    a.axhline(fc.loc["random weights", "knn_top1"], color=INK, lw=1.2, ls="--")
    a.text(150, 9, f"DINO features: 1-2.3 % the whole time\n(random weights {fc.loc['random weights', 'knn_top1']:.1f} %,"
           " pure guessing 0.5 %)", ha="center", fontsize=10, color="#1b7f6b")
    a.axhline(fc.loc["round 03 (supervised)", "knn_top1"], color="#c0392b", lw=1.2, ls="--")
    a.text(300, fc.loc["round 03 (supervised)", "knn_top1"] - 2.5,
           f"round 03 features (with labels): {fc.loc['round 03 (supervised)', 'knn_top1']:.1f} %", ha="right",
           fontsize=9.5, color="#c0392b")
    a.set_ylim(0, 58)
    a.set_title("Do similar birds get similar features? (kNN on validation)", loc="left")
    a.set_xlabel("epoch")
    a.set_ylabel("kNN validation top-1, %")
    grid(a, "both")
    a = ax[1, 1]
    a.plot(h.epoch, h.lr / h.lr.max(), color="#4292c6", lw=2, label="learning rate (scaled to 1)")
    a.plot(h.epoch, h.wd / h.wd.max(), color="#6a51a3", lw=2, label="weight decay 0.04 → 0.4 (scaled)")
    a.plot(h.epoch, (h.teacher_temp - 0.0) / 0.07, color="#e67e22", lw=2, label="teacher temperature 0.04 → 0.07 (scaled)")
    a.plot(h.epoch, (h.teacher_mom - 0.996) / 0.004, color="#1b7f6b", lw=2,
           label="teacher speed: momentum 0.996 → 1 (scaled)")
    a.set_title("The four schedules (what was planned)", loc="left")
    a.set_xlabel("epoch")
    a.set_ylim(-0.05, 1.3)
    a.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    grid(a, "both")
    header(fig, "Step 1 (DINO, no labels): what happened in 300 epochs",
           "5,394 training photos, 4 h 4 min on the RTX 5090. The teacher's answer became almost flat, "
           "so the features never learned to tell birds apart", top=0.92)
    savefig(fig, "pvx4_03_dino_pretraining.png")
    fact(f"dino: first step entropy {st.entropy.iloc[0]:.3f}; step-20 entropy {st.entropy.iloc[19]:.3f}; "
         f"epoch-mean entropy min {h.teacher_entropy.min():.3f} @ {int(h.epoch[h.teacher_entropy.idxmin()])} "
         f"max {h.teacher_entropy.max():.3f} @ {int(h.epoch[h.teacher_entropy.idxmax()])} final {h.teacher_entropy.iloc[-1]:.3f}; "
         f"loss first {h.loss.iloc[0]:.3f} min {h.loss.min():.3f} final {h.loss.iloc[-1]:.3f}; "
         f"kNN max {k.knn_top1.max():.2f} @ {int(k.epoch[k.knn_top1.idxmax()])} final {k.knn_top1.iloc[-1]:.2f}; "
         f"total {h.sec.sum() / 60:.0f} min, median {h.sec.median():.1f} s/ep")


def fig_features():
    fc = pd.read_csv(TAB / "feature_check.csv")
    names = fc.backbone.tolist()
    colours = ["#9e9e9e"] + ["#8fd1bf", "#6cc2aa", "#49b295", "#2fa07f", "#1f8f71", "#1b7f6b"] + ["#c0392b", "#0f4d41"]
    fig, ax = plt.subplots(3, 1, figsize=(12, 14.5))
    panels = [("kNN validation top-1, %\n(higher = similar birds get similar features)", "knn_top1", "{:.1f}"),
              ("How alike the features of different photos are\n(mean cosine; 1 = all the same)", "mean_cosine",
               "{:.2f}"),
              ("How many of the 256 feature directions are used\n(effective rank, higher = richer)", "effective_rank",
               "{:.0f}")]
    y = np.arange(len(names))[::-1]
    for a, (t, key, fmt) in zip(ax, panels):
        v = fc[key].values
        a.barh(y, v, color=colours, height=0.65, edgecolor="white", linewidth=1.5)
        for yi, vi in zip(y, v):
            a.text(vi + max(v) * 0.015, yi, fmt.format(vi), va="center", fontsize=9.5, color=INK)
        a.set_xlim(0, max(v) * 1.18)
        a.set_title(t.replace("\n", " "), loc="left", fontsize=12)
        a.set_yticks(y, names, fontsize=10.5)
        grid(a, "x")
    header(fig, "What the features look like (inference only, 600 validation photos)",
           "DINO squeezed every photo into about 5 directions out of 256: the photos stop looking identical\n"
           "(cosine 0.99 → 0.47), but nothing bird-specific is kept", top=0.94)
    savefig(fig, "pvx4_04_feature_check.png")
    for r in fc.itertuples():
        fact(f"features {r.backbone}: kNN {r.knn_top1:.2f} cos {r.mean_cosine:.3f} erank {r.effective_rank:.1f}")


# ------------------------------------------------------------------------------------------------------------
# 4. paired tests
# ------------------------------------------------------------------------------------------------------------
def fig_paired():
    c = {k: correct(path(k)) for k in RUNS}
    pairs = [(NEW, "r03", "vs round 03\n(only the starting\nweights differ)"),
             (NEW, "e4", "vs round 01 E4"),
             (NEW, "full", "vs round 01 `full`")]
    res = [mcnemar(c[a], c[b]) for a, b, _ in pairs]
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    a = ax[0]
    y = np.arange(len(pairs))[::-1]
    a.barh(y, [r[0] for r in res], color=["#c0392b" if r[0] < 0 else "#1b7f6b" for r in res], height=0.6,
           edgecolor="white", linewidth=2)
    for yi, r in zip(y, res):
        a.text(r[0] - 0.25 if r[0] < 0 else r[0] + 0.25, yi, f"{r[0]:+.2f} pts\np = {r[3]:.0e}",
               ha="right" if r[0] < 0 else "left", va="center", fontsize=9.5, color=INK)
    a.axvline(0, color=INK, lw=1)
    a.set_yticks(y, [p[2] for p in pairs], fontsize=9.5)
    a.set_xlim(min(r[0] for r in res) * 1.6, max(3, max(r[0] for r in res) * 1.6))
    a.set_xlabel("round 04 test top-1 minus the other run, points")
    a.set_title("Round 04 is worse than all three", loc="left")
    grid(a, "x")
    a = ax[1]
    w = 0.38
    a.barh(y + w / 2, [r[1] for r in res], height=w, color=col(NEW), edgecolor="white", label="only round 04 right")
    a.barh(y - w / 2, [r[2] for r in res], height=w, color=[col(b) for _, b, _ in pairs], edgecolor="white")
    a.barh([np.nan], [0], color="#9e9e9e", label="only the other run right (its own colour)")
    for yi, r in zip(y, res):
        a.text(r[1] + 8, yi + w / 2, f"{r[1]}", va="center", fontsize=9.5, color=INK)
        a.text(r[2] + 8, yi - w / 2, f"{r[2]}", va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, [f"vs {lab(b)}" for _, b, _ in pairs], fontsize=9.5)
    a.set_xlim(0, max(max(r[1], r[2]) for r in res) * 1.15)
    a.set_ylim(y[-1] - 0.6, y[0] + 1.1)
    a.set_xlabel("test photos where the two runs disagree")
    a.set_title("Photos fixed and broken", loc="left")
    a.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    grid(a, "x")
    header(fig, f"{NAME}: did the DINO start help?",
           "exact paired test (McNemar) on the 5,794 test photos; one seed (42)", top=0.88)
    savefig(fig, "pvx4_05_paired_tests.png")
    for (a_, b_, _), r in zip(pairs, res):
        fact(f"{a_} vs {b_}: diff {r[0]:+.2f} n10 {r[1]} n01 {r[2]} p {r[3]:.1e}")


# ------------------------------------------------------------------------------------------------------------
# 5. learning curves: round 04 vs round 03
# ------------------------------------------------------------------------------------------------------------
def fig_curves():
    keys = ["e4", OLD, NEW]
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.6))
    for k in keys:
        h = hist(k)
        lw = 2.3 if k in (OLD, NEW) else 1.4
        ax[0, 0].plot(h.epoch, h.val_acc1.rolling(9, center=True, min_periods=1).mean(), color=col(k), lw=lw,
                      label=lab(k))
        ax[0, 1].plot(h.epoch, h.val_loss, color=col(k), lw=lw)
        cl = h.dropna(subset=["clean_acc1"])
        ax[1, 0].plot(cl.epoch, cl.clean_acc1, color=col(k), lw=lw)
        ax[1, 1].plot(cl.epoch, cl.clean_acc1 - cl.val_acc1, color=col(k), lw=lw)
    ax[0, 0].set_title("Validation top-1, % (9-epoch smoothing)", loc="left")
    ax[0, 1].set_title("Validation loss (lower = better)", loc="left")
    ax[1, 0].set_title("Training photos, no augmentation: top-1, %", loc="left")
    ax[1, 1].set_title("Memorizing gap (clean train minus val), points", loc="left")
    for a in ax.flat:
        a.set_xlabel("epoch")
        grid(a, "both")
    ax[0, 0].legend(frameon=False, fontsize=9.5, loc="lower right")
    header(fig, f"{NAME}, step 2: supervised training from the DINO start vs from random weights",
           "identical recipe (round 03 r8 + Mixup/CutMix), 300 epochs each; only the starting weights differ",
           top=0.92)
    savefig(fig, "pvx4_06_learning_curves.png")
    for k in keys:
        h = hist(k)
        cl = h.dropna(subset=["clean_acc1"])
        e99 = cl.loc[cl.clean_acc1 >= 99, "epoch"]
        vmin = h.loc[h.val_loss.idxmin()]
        fact(f"{k}: lowest val loss {vmin.val_loss:.3f} @ {int(vmin.epoch)}, final {h.val_loss.iloc[-1]:.3f}; "
             f"clean >=99 first @ {int(e99.iloc[0]) if len(e99) else None}; final clean {cl.clean_acc1.iloc[-1]:.1f}; "
             f"final gap {(cl.clean_acc1 - cl.val_acc1).iloc[-1]:.1f}; final gate {h.val_gate_mean.iloc[-1]:.3f} "
             f"sparsity {h.val_gate_sparsity.iloc[-1]:.4f}; final val {h.val_acc1.iloc[-1]:.2f}")
        fact(f"  {k} val at epochs: " + ", ".join(f"{e}: {h.loc[h.epoch == e, 'val_acc1'].iloc[0]:.2f}"
                                                 for e in (1, 5, 10, 20, 30, 50, 100, 150, 200, 250, 300)
                                                 if (h.epoch == e).any()))


def fig_head_start():
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.9))
    for k in (OLD, NEW):
        h = hist(k)
        h = h[h.epoch <= 60]
        ax[0].plot(h.epoch, h.val_acc1, "-o", color=col(k), lw=2, ms=3, label=lab(k))
        ax[1].plot(h.epoch, h.train_loss, color=col(k), lw=2, label=lab(k))
    ax[0].set_title("Validation top-1 in the first 60 epochs, %", loc="left")
    ax[1].set_title("Training loss in the first 60 epochs", loc="left")
    for a in ax:
        a.set_xlabel("epoch")
        grid(a, "both")
        a.legend(frameon=False, fontsize=9.5)
    header(fig, "Did the DINO start give a head start?",
           "a useful pretrained start should learn faster at the beginning; here it does not", top=0.85)
    savefig(fig, "pvx4_07_head_start.png")


# ------------------------------------------------------------------------------------------------------------
# 6. attention, calibration, vs round 03, species, confusions, other models
# ------------------------------------------------------------------------------------------------------------
def fig_attention():
    keys = list(RUNS)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1, 1.3]})
    a = ax[0]
    y = np.arange(len(keys))[::-1]
    v = [row(k)["test_attn_in_box"] for k in keys]
    a.barh(y, v, color=[col(k) for k in keys], height=0.6, edgecolor="white", linewidth=2)
    for yi, vi in zip(y, v):
        a.text(vi + 0.005, yi, f"{vi:.2f}", va="center", fontsize=10, color=INK)
    a.axvline(0.34, color=INK, lw=1, ls="--")
    a.text(0.345, y[-1] - 0.45, "chance (box covers 34 %)", fontsize=8.5, color=MUTED)
    a.set_ylim(y[-1] - 0.6, y[0] + 0.45)
    a.set_yticks(y, [lab(k) for k in keys], fontsize=9.5)
    a.set_xlim(0.3, 0.82)
    a.set_xlabel("share of attention inside the bird box (test)")
    a.set_title("Where the model looks", loc="left")
    grid(a, "x")
    a = ax[1]
    for k in keys:
        h = hist(k)
        a.plot(h.epoch, h.val_attn_in_box.rolling(5, center=True, min_periods=1).mean(), color=col(k),
               lw=2.3 if k in (OLD, NEW) else 1.4, label=lab(k))
    a.axhline(0.34, color=INK, lw=1, ls="--")
    a.set_xlabel("epoch")
    a.set_ylabel("attention inside the box (val, smoothed)")
    a.set_title("How it learns to look at the bird", loc="left")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    grid(a, "both")
    header(fig, f"{NAME}: does it look at the bird?",
           "the bird-box loss (weight 0.1) is on in every run; the box is never given to the model as input",
           top=0.86)
    savefig(fig, "pvx4_08_attention_on_bird.png")
    for k in keys:
        h = hist(k)
        i = h.val_attn_in_box.idxmax()
        fact(f"{k} val attn peak {h.val_attn_in_box[i]:.3f} @ {int(h.epoch[i])}, final {h.val_attn_in_box.iloc[-1]:.3f}")


def fig_calibration():
    keys = list(RUNS)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]
    y = np.arange(len(keys))[::-1]
    acc = [row(k)["test_acc1"] for k in keys]
    conf = [mean_conf(k) for k in keys]
    a.barh(y + 0.19, acc, height=0.36, color=[col(k) for k in keys], edgecolor="white", label="right (test top-1)")
    a.barh(y - 0.19, conf, height=0.36, color="white", edgecolor=[col(k) for k in keys], linewidth=1.6, hatch="//",
           label="says (mean confidence)")
    for yi, ac, cf, k in zip(y, acc, conf, keys):
        a.text(ac + 0.5, yi + 0.19, f"right {ac:.1f} %", va="center", fontsize=9, color=INK)
        a.text(cf + 0.5, yi - 0.19, f"says {cf:.1f} %   (ECE {row(k)['test_ece']:.1f})", va="center", fontsize=9,
               color=MUTED)
    a.set_yticks(y, [lab(k) for k in keys], fontsize=9.5)
    a.set_xlim(0, 92)
    a.set_xlabel("%")
    a.set_title("How sure it is vs how often it is right", loc="left")
    a.legend(frameon=False, fontsize=9, loc="upper right")
    grid(a, "x")
    a = ax[1]
    a.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    for k in keys:
        rel = pd.read_csv(path(k) / "test_reliability.csv")
        rel = rel[rel.fraction > 0.002]
        a.plot(rel.confidence, rel.accuracy, "-o", color=col(k), lw=2, ms=4.5, label=lab(k))
    a.set_xlabel("model's confidence")
    a.set_ylabel("actual accuracy")
    a.set_title("Is '70 % sure' right 70 % of the time?", loc="left")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    grid(a, "both")
    header(fig, f"{NAME}: are the confidence numbers honest?",
           "above the dashed line = under-confident (right more often than it says)", top=0.86)
    savefig(fig, "pvx4_09_calibration.png")


def fig_vs_round03():
    a, b = correct(path(NEW)), correct(path(OLD))
    dd, n10, n01, p = mcnemar(a, b)
    b = b.loc[a.index]
    fo = pd.read_csv(path(OLD) / "test_per_class.csv").set_index("class_name").f1
    fn = pd.read_csv(path(NEW) / "test_per_class.csv").set_index("class_name").f1.loc[fo.index]
    dlt = (fn - fo).sort_values()
    dlt[dlt.abs() < 1e-9] = 0.0
    fig, ax = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1, 1.4]})
    a0 = ax[0]
    cats = [("both right", int((a & b).sum()), "#bdbdbd"), ("only round 04 right", n10, col(NEW)),
            ("only round 03 right", n01, col(OLD)), ("both wrong", int((~a & ~b).sum()), "#e0e0e0")]
    yy = np.arange(len(cats))[::-1]
    a0.barh(yy, [c[1] for c in cats], color=[c[2] for c in cats], height=0.6, edgecolor="white", linewidth=2)
    for yi, c in zip(yy, cats):
        a0.text(c[1] + 30, yi, f"{c[1]:,}", va="center", fontsize=10.5, color=INK)
    a0.set_yticks(yy, [c[0] for c in cats], fontsize=10)
    a0.set_xlim(0, max(c[1] for c in cats) * 1.12)
    a0.set_xlabel("test photos (5,794)")
    a0.set_title(f"Photo by photo: {n10} vs {n01}, p = {p:.1g}", loc="left")
    grid(a0, "x")
    a1 = ax[1]
    x = np.arange(len(dlt))
    a1.bar(x, dlt.values, width=1.0, color=[col(NEW) if v > 0 else col(OLD) for v in dlt.values], lw=0)
    a1.axhline(0, color=INK, lw=0.8)
    a1.axhline(dlt.median(), color=INK, lw=1, ls="--")
    a1.text(len(dlt) - 2, dlt.median() - 1.5, f"median species {dlt.median():+.1f}", fontsize=10, color=INK,
            ha="right", va="top")
    a1.text(2, dlt.min() + 1, "biggest losses: " + ", ".join(f"{n} ({dlt[n]:+.0f})" for n in dlt.index[:3]),
            fontsize=9.5, color=INK, va="bottom")
    a1.text(len(dlt) - 2, dlt.max() - 1, "biggest gains: " + ", ".join(f"{n} ({dlt[n]:+.0f})"
                                                                       for n in dlt.index[::-1][:3]),
            fontsize=9.5, color=INK, va="top", ha="right")
    a1.set_ylim(dlt.min() - 4, dlt.max() + 4)
    a1.set_xticks([])
    a1.set_xlabel(f"200 species, sorted by change   ({int((dlt > 0).sum())} better, {int((dlt < 0).sum())} worse, "
                  f"{int((dlt == 0).sum())} unchanged)")
    a1.set_ylabel("F1 change, points")
    a1.set_title("Species by species: test F1, round 04 minus round 03", loc="left")
    grid(a1, "y")
    header(fig, f"{NAME}: round 04 (DINO start) vs round 03 (random start)",
           "the same 5,794 test photos; p = exact paired test on the photos where the two models disagree", top=0.92)
    savefig(fig, "pvx4_10_vs_round03.png")
    fact(f"r04 vs r03: diff {dd:+.2f} n10 {n10} n01 {n01} p {p:.1e}; both right {int((a & b).sum())} "
         f"both wrong {int((~a & ~b).sum())}; species better {int((dlt > 0).sum())} worse {int((dlt < 0).sum())} "
         f"same {int((dlt == 0).sum())} median {dlt.median():+.2f}")
    fact("  species gains: " + ", ".join(f"{n} {dlt[n]:+.1f}" for n in dlt.index[::-1][:3]) +
         " | losses: " + ", ".join(f"{n} {dlt[n]:+.1f}" for n in dlt.index[:3]))


def fig_species():
    pc = pd.read_csv(path(NEW) / "test_per_class.csv").sort_values("f1")
    worst, top = pc.head(10), pc.tail(10)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, dd, c, t in [(axs[0], top, "#08519c", "10 easiest species (test F1)"),
                         (axs[1], worst, "#c0395b", "10 hardest species (test F1)")]:
        ax.barh(dd.class_name, dd.f1, color=c)
        for yv, v in enumerate(dd.f1):
            ax.text(v + 1, yv, f"{v:.1f}", va="center", fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_title(t, loc="left")
        ax.tick_params(axis="y", labelsize=9)
        grid(ax, "x")
    header(fig, f"{NAME}, round 04: which species are easy and which are hard?", "F1 on the test photos of each species",
           top=0.86)
    savefig(fig, "pvx4_11_species.png")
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
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(labs[::-1], list(t.values)[::-1], color="#08519c")
    for yv, ((a_, _), n) in enumerate(list(t.items())[::-1]):
        ax.text(n + 0.2, yv, f"{n} photos ({100 * n / sup[a_]:.0f} % of the species)", va="center", fontsize=9)
    ax.set_xlim(0, max(t.values) * 1.6)
    ax.set_xlabel("test photos")
    ax.tick_params(axis="y", labelsize=9)
    grid(ax, "x")
    header(fig, f"{NAME}, round 04: most common mistakes", "true species → predicted species", top=0.86)
    savefig(fig, "pvx4_12_confusions.png")
    fact("confusions: " + "; ".join(f"{l} {n}" for l, n in zip(labs, t.values)))


def fig_models():
    items = [(lab(k), row(k)["test_acc1"], col(k), 4.27) for k in RUNS]
    cmap = {"Plain ViT": "#08519c", "CNN small": "#74c476", "CNN large": "#238b45"}
    for nm, p in OTHERS.items():
        f = p / "test_metrics.json"
        if f.exists():
            r = json.loads(f.read_text())["row"]
            items.append((nm, r["test_acc1"], cmap[nm.split(" (")[0]], r.get("params_M", np.nan)))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y = np.arange(len(items))
    ax.barh(y, [t[1] for t in items], color=[t[2] for t in items], height=0.62, edgecolor="white", linewidth=2)
    for yi, t in zip(y, items):
        ax.text(t[1] + 0.3, yi, f"{t[1]:.2f} %   ({t[3]:.2f} M params)", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if t[0] == lab(NEW) else "normal")
    ax.set_yticks(y, [("PatchVision-X " + t[0][0].lower() + t[0][1:]) if t[0].startswith("Round") else t[0]
                      for t in items], fontsize=9.5)
    ax.set_xlim(30, max(t[1] for t in items) + 9)
    ax.set_xlabel("test top-1, %")
    grid(ax, "x")
    header(fig, "Round 04 against every model's best run so far",
           "all trained on CUB-200-2011 only (no outside photos), seed 42, same 5,794 test photos", top=0.86)
    savefig(fig, "pvx4_13_against_other_models.png")
    fact("models: " + "; ".join(f"{t[0]} {t[1]:.2f} ({t[3]:.2f} M)" for t in items[::-1]))
    for nm in OTHERS:
        r = mcnemar(correct(path(NEW)), correct(OTHERS[nm]))
        fact(f"r04 vs {nm}: diff {r[0]:+.2f} n10 {r[1]} n01 {r[2]} p {r[3]:.1e}")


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
    ax.set_xlim(0, 430)
    ax.set_ylim(0, 60)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation top-1, % (9-epoch smoothing)")
    grid(ax, "both")
    fig.tight_layout()

    def update(e):
        ax.set_title(f"{NAME}: round 04 (DINO start) vs earlier rounds, epoch {e}/300", loc="left", fontsize=11.5)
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

    FuncAnimation(fig, update, frames=frames, blit=False).save(ANI / "pvx4_race.gif", writer=PillowWriter(fps=12),
                                                               dpi=85)
    plt.close(fig)
    print("wrote", ANI / "pvx4_race.gif")


# ------------------------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------------------------
def tables():
    lines = ["| Run | Starting weights | Best epoch | Val top-1 | Gap (pts) | **Test top-1** | Test top-5 | "
             "Test macro-F1 | Test ECE | Attention in box |", "|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for k in RUNS:
        r = row(k)
        b = "**" if k == NEW else ""
        start = "DINO teacher (step 1)" if k == NEW else "random"
        lines.append(f"| {b}{lab(k)}{b} | {start} | {r['best_epoch']} | {r['val_acc1_at_best']:.2f} % | "
                     f"{r['overfit_gap_clean_minus_val']:.1f} | {b}{r['test_acc1']:.2f} %{b} | {r['test_acc5']:.2f} % | "
                     f"{r['test_macro_f1']:.2f} % | {r['test_ece']:.2f} % | {r['test_attn_in_box']:.2f} |")
        out.append({"run": k, "label": lab(k), "start": start, "best_epoch": r["best_epoch"],
                    "val_top1": r["val_acc1_at_best"], "gap": r["overfit_gap_clean_minus_val"],
                    "test_top1": r["test_acc1"], "test_top5": r["test_acc5"], "test_f1": r["test_macro_f1"],
                    "test_ece": r["test_ece"], "attn": r["test_attn_in_box"]})
    (TAB / "patchvision_x_round04.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(out).to_csv(TAB / "patchvision_x_round04.csv", index=False)
    c = {k: correct(path(k)) for k in RUNS}
    sig = ["| Round 04 vs | Change, test top-1 (pts) | Only round 04 right | Only the other right | p (exact paired test) | "
           "Significant at 5 %? |", "|---|---|---|---|---|---|"]
    for k in ["r03", "e4", "full"]:
        dd, n10, n01, p = mcnemar(c[NEW], c[k])
        sig.append(f"| {lab(k)} | {dd:+.2f} | {n10} | {n01} | {p:.1e} | {'yes' if p < 0.05 else 'no'} |")
    (TAB / "patchvision_x_round04_significance.md").write_text("\n".join(sig) + "\n", encoding="utf-8")
    h = pd.read_csv(SSL_DIR / "history.csv").dropna(subset=["knn_top1"])
    (TAB / "dino_pretraining_knn.md").write_text(
        "| Epoch | DINO loss | Teacher entropy (max 8.32) | kNN val top-1 | 1-NN val top-1 |\n|---|---|---|---|---|\n" +
        "\n".join(f"| {int(r.epoch)} | {r.loss:.3f} | {r.teacher_entropy:.3f} | {r.knn_top1:.2f} % | {r.nn1_top1:.2f} % |"
                  for r in h.itertuples()) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n".join(sig))


if __name__ == "__main__":
    fig_overview()
    fig_views()
    fig_dino()
    fig_features()
    fig_paired()
    fig_curves()
    fig_head_start()
    fig_attention()
    fig_calibration()
    fig_vs_round03()
    fig_species()
    fig_models()
    tables()
    gif_race()
    (HERE / "docs" / "facts.txt").write_text("\n".join(FACTS) + "\n", encoding="utf-8")
