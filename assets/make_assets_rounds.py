"""Figures and animation for section 11 of the top-level README (rounds 01 to 04, all four models).

    python assets/make_assets_rounds.py          (from the repo root)

Reads only finished results (test_metrics.json, test_predictions.csv, history.csv) of every round and writes
assets/figures/12_* ... 16_*, assets/animations/best_models_race.gif and assets/tables/rounds_*.md / facts_rounds.txt.
Colours match make_assets.py: plain ViT grey, PatchVision-X blue, CNN small orange, CNN large green.
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, ANI, TAB = ROOT / "assets" / "figures", ROOT / "assets" / "animations", ROOT / "assets" / "tables"
COL = {"vit": "#8c8c8c", "pvx": "#1f77b4", "cs": "#ff7f0e", "cl": "#2ca02c"}
NAME = {"vit": "Plain ViT (4.31 M)", "pvx": "PatchVision-X (4.27 M)", "cs": "CNN small (4.22 M)",
        "cl": "CNN large (11.28 M)"}
V, X, C = ROOT / "Vision_Transformer", ROOT / "ViT_PatchVisionX", ROOT / "CNN_Baseline"
# (model, round label, run label, folder)
RUNS = [
    ("vit", "01", "base", V / "01_strongaug_mixup_cutmix/results/base/seed42"),
    ("vit", "02", "r8", V / "02_autoaug_nomix_regularization/results/vit_base/r8_combined/seed42"),
    ("pvx", "01", "full", X / "01_strongaug_mixup_cutmix/results/full/seed42"),
    ("pvx", "01", "E4", X / "01_strongaug_mixup_cutmix/results/ovf5_dp0.3_autoaug/seed42"),
    ("pvx", "02", "r8", X / "02_autoaug_nomix_regularization/results/patchvision_x/r8_combined/seed42"),
    ("pvx", "03", "r8 + Mixup/CutMix", X / "03_autoaug_mixup_regularization/results/patchvision_x/r8_mixup_cutmix/seed42"),
    ("pvx", "04", "DINO start", X / "04_self_supervised_learning/results/patchvision_x/r8_mixup_cutmix_dino/seed42"),
    ("cs", "01", "cnn_small", C / "01_strongaug_mixup_cutmix/results/cnn_small/seed42"),
    ("cs", "02", "r8", C / "02_autoaug_nomix_regularization/results/cnn_small/r8_combined/seed42"),
    ("cl", "01", "cnn_large", C / "01_strongaug_mixup_cutmix/results/cnn_large/seed42"),
    ("cl", "02", "r8", C / "02_autoaug_nomix_regularization/results/cnn_large/r8_combined/seed42"),
]
ROUND02 = {"vit": V / "02_autoaug_nomix_regularization/results/vit_base",
           "pvx": X / "02_autoaug_nomix_regularization/results/patchvision_x",
           "cs": C / "02_autoaug_nomix_regularization/results/cnn_small",
           "cl": C / "02_autoaug_nomix_regularization/results/cnn_large"}
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "bold", "axes.titlesize": 12})
FACTS: list[str] = []


def fact(s):
    FACTS.append(s)
    print(s)


def row(d):
    return json.loads((Path(d) / "test_metrics.json").read_text())["row"]


def correct(d):
    p = pd.read_csv(Path(d) / "test_predictions.csv").set_index("image_id")
    return p.pred == p.label


def mcnemar(a, b):
    ca, cb = correct(a), correct(b)
    cb = cb.loc[ca.index]
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n, k = n10 + n01, min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return (ca.mean() - cb.mean()) * 100, n10, n01, p


def header(fig, title, sub, top=0.88):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, top + 0.03, sub, fontsize=10, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, top))


def save(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def grid(a, axis="y"):
    a.grid(axis=axis, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def get(model, rnd, label=None):
    for m, r, l, d in RUNS:
        if m == model and r == rnd and (label is None or l == label):
            return d
    raise KeyError((model, rnd, label))


# ------------------------------------------------------------------------------------------------------------
def fig_journey():
    fig, ax = plt.subplots(2, 1, figsize=(12, 11), gridspec_kw={"height_ratios": [1.25, 1]})
    a = ax[0]
    xs = {"01": 0, "02": 1, "03": 2, "04": 3}
    for m in ("pvx", "cl", "cs", "vit"):
        pts = [(xs[r], row(d)["test_acc1"], l) for mm, r, l, d in RUNS if mm == m and l != "E4"]
        a.plot([p[0] for p in pts[:3]] if m == "pvx" else [p[0] for p in pts],
               [p[1] for p in pts[:3]] if m == "pvx" else [p[1] for p in pts], "-o", color=COL[m], lw=2.6, ms=9,
               label=NAME[m])
        for x, y, l in pts:
            a.annotate(f"{y:.2f} %", (x, y), xytext=(10, -4 if m != "cs" else -14), textcoords="offset points",
                       fontsize=10, color=INK, fontweight="bold" if (m == "pvx" and x == 2) else "normal")
    p03, p04 = row(get("pvx", "03"))["test_acc1"], row(get("pvx", "04"))["test_acc1"]
    a.plot([2, 3], [p03, p04], "--o", color=COL["pvx"], lw=2, ms=9, alpha=0.6)
    e4 = row(get("pvx", "01", "E4"))["test_acc1"]
    a.plot([0.0], [e4], "D", color=COL["pvx"], ms=9, mfc="white", mew=2)
    a.annotate(f"E4 (tuned round 01) {e4:.2f} %", (0, e4), xytext=(10, 2), textcoords="offset points", fontsize=10)
    a.set_xticks([0, 1, 2, 3], ["Round 01\nstrong aug + Mixup/CutMix\nsame untuned recipe",
                                "Round 02\nauto aug, no Mixup/CutMix\neach model tuned (r0 to r8)",
                                "Round 03\nround 02 r8 + Mixup/CutMix\n(PatchVision-X only)",
                                "Round 04\nDINO pretraining first\n(PatchVision-X only)"], fontsize=9.5)
    a.set_xlim(-0.3, 3.6)
    a.set_ylim(36, 58)
    a.set_ylabel("test top-1, %")
    a.set_title("Test top-1 of each model's final run in each round", loc="left")
    a.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    grid(a, "both")
    b = ax[1]
    steps = [("vit", "Plain ViT: round 01 → 02", get("vit", "01"), get("vit", "02")),
             ("cs", "CNN small: round 01 → 02", get("cs", "01"), get("cs", "02")),
             ("cl", "CNN large: round 01 → 02", get("cl", "01"), get("cl", "02")),
             ("pvx", "PatchVision-X: round 01 `full` → 02 r8", get("pvx", "01", "full"), get("pvx", "02")),
             ("pvx", "PatchVision-X: round 02 r8 → 03", get("pvx", "02"), get("pvx", "03")),
             ("pvx", "PatchVision-X: round 03 → 04 (DINO)", get("pvx", "03"), get("pvx", "04"))]
    res = [mcnemar(new, old) for _, _, old, new in steps]
    y = np.arange(len(steps))[::-1]
    b.barh(y, [r[0] for r in res], color=[COL[s[0]] for s in steps], height=0.6, edgecolor="white")
    for yi, r in zip(y, res):
        b.text(max(r[0], 0) + 0.2, yi, f"{r[0]:+.2f}  ({r[1]} fixed / {r[2]} broken, p = {r[3]:.0e})",
               va="center", ha="left", fontsize=9.5)
    b.axvline(0, color=INK, lw=1)
    b.set_yticks(y, [s[1] for s in steps], fontsize=10)
    b.set_xlim(-16, 14)
    b.set_xlabel("change in test top-1, points (paired, same 5,794 photos)")
    b.set_title("What each step did", loc="left")
    grid(b, "x")
    header(fig, "Every round, every model", "seed 42, the same 5,794 test photos; all trained from scratch on CUB only",
           top=0.93)
    save(fig, "12_rounds_journey.png")
    for s, r in zip(steps, res):
        fact(f"step {s[1]}: {r[0]:+.2f} {r[1]}/{r[2]} p {r[3]:.1e}")


def fig_round02():
    keys = ["vit", "cs", "pvx", "cl"]
    runs = ["r0_reference", "r1_droppath0.2", "r2_droppath0.4", "r3_droppath0.5", "r4_labelsmooth0.2", "r5_wd0.1",
            "r6_wd0.2", "r7_sam", "r8_combined"]
    short = ["r0\nreference", "r1\ndp 0.2", "r2\ndp 0.4", "r3\ndp 0.5", "r4\nLS 0.2", "r5\nWD 0.1", "r6\nWD 0.2",
             "r7\nSAM", "r8\ncombined"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 10.5))
    a = ax[0]
    w = 0.2
    x = np.arange(len(runs))
    tab = {}
    for i, k in enumerate(keys):
        v = [row(ROUND02[k] / r / "seed42")["val_acc1_at_best"] for r in runs]
        tab[k] = [row(ROUND02[k] / r / "seed42")["test_acc1"] for r in runs]
        a.bar(x + (i - 1.5) * w, v, width=w, color=COL[k], label=NAME[k], edgecolor="white")
    a.set_xticks(x, short, fontsize=9.5)
    a.set_ylim(30, 56)
    a.set_ylabel("validation top-1, % (decides)")
    a.set_title("Round 02: one change at a time (r1 to r7), then the winners combined (r8)", loc="left")
    a.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper left")
    grid(a)
    b = ax[1]
    r8 = {k: ROUND02[k] / "r8_combined" / "seed42" for k in keys}
    order = sorted(keys, key=lambda k: row(r8[k])["test_acc1"])
    yy = np.arange(len(order))
    vals = [row(r8[k])["test_acc1"] for k in order]
    b.barh(yy, vals, color=[COL[k] for k in order], height=0.6, edgecolor="white")
    for yi, k, v in zip(yy, order, vals):
        r = row(r8[k])
        b.text(v + 0.3, yi, f"{v:.2f} %   gap {r['overfit_gap_clean_minus_val']:.1f} pts   ECE {r['test_ece']:.1f} %",
               va="center", fontsize=10)
    b.set_yticks(yy, [NAME[k] for k in order], fontsize=10)
    b.set_xlim(30, 62)
    b.set_xlabel("test top-1, % (final run r8 of each model)")
    d, n10, n01, p = mcnemar(r8["cl"], r8["pvx"])
    b.set_title(f"Round 02 final runs, like for like: CNN large is ahead of PatchVision-X by {d:.2f} "
                f"({n10} vs {n01} photos, p = {p:.2f})", loc="left", fontsize=11)
    grid(b, "x")
    header(fig, "Round 02: every model got its own tuning",
           "auto augmentation, no Mixup/CutMix, 300 epochs, EMA on, same r0 to r8 runs for all four models", top=0.92)
    save(fig, "13_round02_all_models.png")
    for k in keys:
        fact(f"round02 {k} test: " + ", ".join(f"{r.split('_')[0]} {t:.2f}" for r, t in zip(runs, tab[k])))
    for a_, b_ in [("pvx", "cl"), ("pvx", "cs"), ("pvx", "vit"), ("cl", "cs"), ("cs", "vit")]:
        r = mcnemar(r8[a_], r8[b_])
        fact(f"round02 r8 {a_} vs {b_}: {r[0]:+.2f} {r[1]}/{r[2]} p {r[3]:.1e}")


def fig_best():
    best = [("PatchVision-X round 03", get("pvx", "03"), "pvx"), ("PatchVision-X round 01 E4", get("pvx", "01", "E4"), "pvx"),
            ("CNN large round 02 r8", get("cl", "02"), "cl"), ("PatchVision-X round 02 r8", get("pvx", "02"), "pvx"),
            ("CNN small round 02 r8", get("cs", "02"), "cs"), ("PatchVision-X round 04 (DINO)", get("pvx", "04"), "pvx"),
            ("Plain ViT round 02 r8", get("vit", "02"), "vit")]
    best = sorted(best, key=lambda t: row(t[1])["test_acc1"])
    fig, ax = plt.subplots(figsize=(12, 5.8))
    y = np.arange(len(best))
    ref = get("pvx", "03")
    for yi, (lab, d, m) in zip(y, best):
        r = row(d)
        ax.barh(yi, r["test_acc1"], color=COL[m], height=0.62, edgecolor="white",
                alpha=1.0 if "round 03" in lab else 0.75)
        txt = f"{r['test_acc1']:.2f} %   ({r['params_M']:.2f} M)"
        if d != ref:
            dd, n10, n01, p = mcnemar(ref, d)
            txt += f"   round 03 is {dd:+.2f} (p = {p:.0e})"
        ax.text(r["test_acc1"] + 0.3, yi, txt, va="center", fontsize=10,
                fontweight="bold" if d == ref else "normal")
    ax.set_yticks(y, [b[0] for b in best], fontsize=10)
    ax.set_xlim(30, 75)
    ax.set_xlabel("test top-1, %")
    grid(ax, "x")
    header(fig, "The best runs so far", "PatchVision-X round 03 is the most accurate model in the project. "
           "The CNNs and the plain ViT have no round 03 yet", top=0.86)
    save(fig, "14_best_runs.png")


def fig_scatter():
    fig, ax = plt.subplots(figsize=(12, 7))
    rounds_marker = {"01": "o", "02": "s", "03": "D", "04": "X"}
    pts = []
    for m, base in ROUND02.items():
        for d in sorted(base.glob("*/seed42")):
            pts.append((m, "02", d))
    for m, rnd, l, d in RUNS:
        if rnd != "02":
            pts.append((m, rnd, d))
    for sub in ("ovf1_droppath0.3", "ovf2_wd0.1", "ovf3_autoaug", "ovf4_dropout0.1", "ovf6_all_four"):
        pts.append(("pvx", "01", X / "01_strongaug_mixup_cutmix/results" / sub / "seed42"))
    for m, rnd, d in pts:
        r = row(d)
        ax.scatter(r["overfit_gap_clean_minus_val"], r["test_acc1"], s=90, color=COL[m], marker=rounds_marker[rnd],
                   edgecolor="white", linewidth=1, alpha=0.9)
    for m in COL:
        ax.scatter([], [], s=90, color=COL[m], label=NAME[m])
    for r_, mk in rounds_marker.items():
        ax.scatter([], [], s=90, color="#bbbbbb", marker=mk, label=f"round {r_}")
    r3 = row(get("pvx", "03"))
    ax.annotate("PatchVision-X round 03\n(best)", (r3["overfit_gap_clean_minus_val"], r3["test_acc1"]),
                xytext=(15, 0), textcoords="offset points", fontsize=10, fontweight="bold", va="center")
    ax.text(0.98, 0.97, "goal: up and to the left\n(more accurate, less memorizing)", transform=ax.transAxes,
            va="top", ha="right", fontsize=10, color="#2a7a2a")
    r4 = row(get("pvx", "04"))
    ax.annotate("PatchVision-X round 04 (DINO)", (r4["overfit_gap_clean_minus_val"], r4["test_acc1"]),
                xytext=(12, 0), textcoords="offset points", fontsize=9.5, va="center")
    ax.set_xlabel("memorizing gap: clean training top-1 minus validation top-1 (points)")
    ax.set_ylabel("test top-1, %")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower left")
    grid(ax, "both")
    header(fig, f"All {len(pts)} finished runs: accuracy against memorizing",
           "every model still learns its training photos almost by heart (gap 45 to 63 points)", top=0.9)
    save(fig, "15_all_runs_accuracy_vs_memorizing.png")
    fact(f"scatter runs: {len(pts)}")


def gif_race():
    runs = [("pvx", "PatchVision-X round 03", get("pvx", "03")), ("cl", "CNN large round 02 r8", get("cl", "02")),
            ("cs", "CNN small round 02 r8", get("cs", "02")), ("vit", "Plain ViT round 02 r8", get("vit", "02"))]
    sm = {l: pd.read_csv(d / "history.csv").set_index("epoch").val_acc1.rolling(9, center=True, min_periods=1).mean()
          for _, l, d in runs}
    frames = list(range(5, 301, 5)) + [300] * 12
    fig, ax = plt.subplots(figsize=(10.5, 5))
    lines = {l: ax.plot([], [], color=COL[m], lw=2.4)[0] for m, l, _ in runs}
    tags = {l: ax.text(0, 0, "", fontsize=9, va="center") for _, l, _ in runs}
    ax.set_xlim(0, 430)
    ax.set_ylim(0, 60)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation top-1, % (9-epoch smoothing)")
    grid(ax, "both")
    fig.tight_layout()

    def update(e):
        ax.set_title(f"Best run of each model, epoch {e}/300", loc="left", fontsize=12)
        ends = sorted((sm[l].loc[:e].values[-1], l) for _, l, _ in runs)
        last = -99
        for v, l in ends:
            s = sm[l].loc[:e]
            lines[l].set_data(s.index, s.values)
            yv = max(v, last + 2.4)
            last = yv
            tags[l].set_position((s.index[-1] + 8, yv))
            tags[l].set_text(f"{l}  {v:.1f}")
        return []

    FuncAnimation(fig, update, frames=frames).save(ANI / "best_models_race.gif", writer=PillowWriter(fps=12), dpi=85)
    plt.close(fig)
    print("wrote", ANI / "best_models_race.gif")


def tables():
    lines = ["| Model | Round | Run | Val top-1 | **Test top-1** | Test top-5 | Macro-F1 | Gap (pts) | ECE | Best epoch / run |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, rnd, l, d in RUNS:
        r = row(d)
        lines.append(f"| {NAME[m]} | {rnd} | {l} | {r['val_acc1_at_best']:.2f} % | {r['test_acc1']:.2f} % | "
                     f"{r['test_acc5']:.2f} % | {r['test_macro_f1']:.2f} % | {r['overfit_gap_clean_minus_val']:.1f} | "
                     f"{r['test_ece']:.2f} % | {r['best_epoch']} / {r['epochs_run']} |")
    (TAB / "rounds_final_runs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    for d in (FIG, ANI, TAB):
        d.mkdir(parents=True, exist_ok=True)
    fig_journey()
    fig_round02()
    fig_best()
    fig_scatter()
    gif_race()
    tables()
    (TAB / "facts_rounds.txt").write_text("\n".join(FACTS) + "\n", encoding="utf-8")
