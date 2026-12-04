"""Rebuilds the figures and tables of the round 05 README from the finished runs. Validation data only.

Run from inside ViT_PatchVisionX/05_annotation_guidance/:  python docs/make_figures.py
Writes docs/figures/g01 ... g04 and docs/facts.txt (every number quoted in the README).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RESULTS, OUT = HERE / "results", HERE / "docs" / "figures"

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # checked for colour-blind separation
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 160,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})

LABELS = {"g_none": "No annotations", "g_box": "Bird boxes", "g_keypoints": "Part keypoints",
          "g_both": "Boxes and keypoints", "g_box_p12": "Bird boxes, 12 x 12 patches",
          "g_keypoints_p12": "Part keypoints, 12 x 12 patches",
          "g_box_pretrained": "Bird boxes, after self-supervised pretraining"}


def history(run, seed):
    return pd.read_csv(RESULTS / run / f"seed{seed}" / "history.csv")


def seeds_of(run):
    return sorted(int(p.parent.name[4:]) for p in (RESULTS / run).glob("seed*/val_metrics.json"))


def score(h):
    """The protocol's decision score: the best 10-epoch rolling mean of validation top-1."""
    return float(h["val_acc1"].rolling(10).mean().max())


def at_best(h, column):
    return float(h.loc[h["val_acc1"].idxmax(), column])


def clean_axes(ax, grid_axis):
    for side in ("top", "right", "left" if grid_axis == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def summary_table():
    rows = []
    for run in [*LABELS, "g_keypoints_f0.005", "g_keypoints_f0.01", "g_keypoints_f0.05", "g_keypoints_f0.1", "base", "full"]:
        for seed in seeds_of(run):
            h = history(run, seed)
            best = h.loc[h["val_acc1"].idxmax()]
            recorded = json.loads((RESULTS / run / f"seed{seed}" / "val_metrics.json").read_text())["row"]
            rows.append({"run": run, "seed": seed, "score": score(h), "best_val_top1": best["val_acc1"],
                         "best_epoch": int(best["epoch"]), "gap": recorded["overfit_gap_clean_minus_val"],
                         "attention_on_bird": best.get("val_attn_in_box"),
                         "part_error": best.get("val_part_error_assigned")})
    return pd.DataFrame(rows)


def fig_annotations(table):
    runs = ["g_none", "g_box", "g_keypoints", "g_both", "g_box_p12", "g_keypoints_p12"]
    means = table.groupby("run")["score"].mean()
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = range(len(runs))[::-1]
    ax.barh(list(y), [means[r] for r in runs], height=0.5, color=BLUE)
    for yi, run in zip(y, runs):
        per_seed = table.loc[table["run"] == run, "score"]
        if len(per_seed) > 1:
            ax.scatter(per_seed, [yi] * len(per_seed), s=26, color="white", edgecolor=TEXT, linewidth=1, zorder=3)
        edge = max(means[run], per_seed.max())                     # the label starts after the last seed dot
        ax.text(edge + 0.5, yi, f"{means[run]:.1f}", va="center", fontweight="bold")
        ax.text(edge + 2.7, yi, f"{len(per_seed)} seed{'s' if len(per_seed) > 1 else ''}", va="center", color=MUTED,
                fontsize=8.5)
    ax.set_yticks(list(y), [LABELS[r] for r in runs])
    ax.set_xlim(40, 70)
    ax.set_xlabel("Validation top-1 (%), best 10-epoch mean")
    ax.set_title("Keypoints help more than boxes, and finer patches help most")
    clean_axes(ax, "x")
    fig.text(0.01, -0.03, "Bars start at 40 %. Dots are single seeds. 600 validation photos; the test set was not read.",
             color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "g01_annotations.png")
    plt.close(fig)


def fig_curves():
    series = [("g_none", BLUE), ("g_box", ORANGE), ("g_keypoints", AQUA), ("g_keypoints_p12", YELLOW)]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ends = []
    for run, color in series:
        h = history(run, 42)
        smooth = h["val_acc1"].rolling(10, min_periods=1).mean()
        ax.plot(h["epoch"], smooth, color=color, linewidth=2, label=LABELS[run])
        ends.append([float(smooth.iloc[-1]), LABELS[run]])
    ends.sort()
    ends[0].append(ends[0][0])
    for i in range(1, len(ends)):                                 # keep the end labels from touching
        ends[i].append(max(ends[i][0], ends[i - 1][2] + 3.0))
    for value, label, y in ends:
        ax.text(304, y, f"{label}  {value:.1f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation top-1 (%)")
    ax.set_title("Validation accuracy during training, seed 42")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    clean_axes(ax, "y")
    fig.text(0.01, -0.03, "10-epoch rolling mean.", color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "g02_validation_curves.png")
    plt.close(fig)


def fig_budget(table):
    shares = [("g_none", "0 %"), ("g_keypoints_f0.005", "0.5 %"), ("g_keypoints_f0.01", "1 %"),
              ("g_keypoints_f0.05", "5 %"), ("g_keypoints_f0.1", "10 %"), ("g_keypoints", "100 %")]
    rows = [table[(table["run"] == run) & (table["seed"] == 42)].iloc[0] for run, _ in shares]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for ax, column, title, limits, fmt in ((axes[0], "score", "Validation top-1 (%)", (50, 58), "{:.1f}"),
                                           (axes[1], "part_error", "Part error (share of image width)", (0, 0.24), "{:.3f}")):
        values = [r[column] for r in rows]
        ax.bar(range(len(shares)), values, width=0.5, color=BLUE)
        for i, v in enumerate(values):
            ax.text(i, v + (limits[1] - limits[0]) * 0.02, fmt.format(v), ha="center", fontsize=8.5)
        ax.set_xticks(range(len(shares)), [label for _, label in shares])
        ax.set_ylim(*limits)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training photos with keypoints")
        clean_axes(ax, "y")
    fig.suptitle("About 5 % of the keypoints give the full gain (seed 42)", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, -0.04, "The accuracy bars start at 50 %.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "g03_keypoint_budget.png")
    plt.close(fig)


def fig_signals(table):
    runs = ["g_none", "g_box", "g_keypoints", "g_both"]
    means = table.groupby("run")[["attention_on_bird", "part_error"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ax, column, title, limit, fmt in ((axes[0], "attention_on_bird", "Attention on the bird", 0.8, "{:.2f}"),
                                          (axes[1], "part_error", "Part error", 0.25, "{:.3f}")):
        values = [means.loc[r, column] for r in runs]
        ax.barh(range(len(runs))[::-1], values, height=0.5, color=BLUE)
        for yi, v in zip(range(len(runs))[::-1], values):
            ax.text(v + limit * 0.02, yi, fmt.format(v), va="center", fontsize=8.5)
        ax.set_yticks(range(len(runs))[::-1], [LABELS[r] for r in runs] if ax is axes[0] else [""] * len(runs))
        ax.set_xlim(0, limit)
        ax.set_title(title, fontsize=10)
        clean_axes(ax, "x")
    fig.suptitle("Boxes and keypoints teach different things", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, -0.04, "Attention on the bird: share of attention inside the bird box, higher is better. Part error: "
             "distance from a pooling query\nto its part as a share of the image width, lower is better. Validation "
             "photos, mean over seeds.", color=MUTED, fontsize=8.5, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "g04_what_each_signal_teaches.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = summary_table()
    fig_annotations(table)
    fig_curves()
    fig_budget(table)
    fig_signals(table)
    means = table.groupby("run")["score"].agg(["mean", "count"])
    lines = [f"{r.run} seed {r.seed}: score {r.score:.2f}, best {r.best_val_top1:.2f} at epoch {r.best_epoch}, "
             f"gap {r.gap:.1f}, attention on bird {r.attention_on_bird:.3f}, part error {r.part_error:.3f}"
             for r in table.itertuples()]
    lines += [f"{run}: mean score {row['mean']:.2f} over {int(row['count'])} seed(s)" for run, row in means.iterrows()]
    for a, b in (("g_keypoints", "g_box"), ("g_box", "g_none"), ("g_both", "g_keypoints"), ("g_box_p12", "g_box"),
                 ("g_keypoints_p12", "g_keypoints"), ("g_box_pretrained", "g_box")):
        same_seeds = sorted(set(seeds_of(a)) & set(seeds_of(b)))
        sub = table[table["seed"].isin(same_seeds)].groupby("run")["score"].mean()
        lines.append(f"{a} minus {b}: {sub[a] - sub[b]:+.2f} on seeds {same_seeds}")
    (HERE / "docs" / "facts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
