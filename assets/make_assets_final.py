"""Section 13 of the top-level README: every final run of the project on one scale.

The only measure all runs share is the best validation top-1 on the same 600 photos, so that is what is drawn.
Rounds 01 to 04 are read from assets/tables/rounds_final_runs.md, round 05 from its val_metrics.json files.

Run from the repo root:  python assets/make_assets_final.py
Writes assets/figures/16_all_final_runs_validation.png and assets/tables/final_summary.md.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ROUND05 = ROOT / "ViT_PatchVisionX" / "05_annotation_guidance" / "results"
CNN03 = ROOT / "CNN_Baseline" / "03_protocol_references" / "results"
TEXT, MUTED, GRID, BLUE, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#9c9c9c"


def rounds_table():
    """(model, round, run) -> (validation top-1, test top-1) from the rounds 01 to 04 table."""
    rows = {}
    for line in (ROOT / "assets" / "tables" / "rounds_final_runs.md").read_text().splitlines()[2:]:
        cells = [c.strip().replace("*", "") for c in line.strip("|").split("|")]
        rows[(cells[0].split(" (")[0], cells[1], cells[2])] = (float(cells[3].rstrip(" %")), float(cells[4].rstrip(" %")))
    return rows


def best_validation(folder, run):
    """Best validation top-1 of a round 05 run, averaged over its finished seeds, and the number of seeds."""
    values = [json.loads(f.read_text())["row"]["best_val_acc1"] for f in sorted((folder / run).glob("seed*/val_metrics.json"))]
    return sum(values) / len(values), len(values)


def collect():
    r = rounds_table()
    rows = [("Plain ViT, tuned (round 02)", *r[("Plain ViT", "02", "r8")], 1),
            ("CNN small, tuned (round 02)", *r[("CNN small", "02", "r8")], 1),
            ("CNN large, tuned (round 02)", *r[("CNN large", "02", "r8")], 1),
            ("PatchVision-X, first recipe (round 01)", *r[("PatchVision-X", "01", "full")], 1),
            ("PatchVision-X, E4 recipe (round 01)", *r[("PatchVision-X", "01", "E4")], 1),
            ("PatchVision-X, best recipe (round 03)", *r[("PatchVision-X", "03", "r8 + Mixup/CutMix")], 1),
            ("PatchVision-X after DINO pretraining (round 04)", *r[("PatchVision-X", "04", "DINO start")], 1)]
    for label, folder, run in (("PVTv2-B0, untuned (CNN round 03)", CNN03, "pvtv2_b0"),
                               ("PatchVision-X, no annotations (round 05)", ROUND05, "g_none"),
                               ("PatchVision-X, bird boxes (round 05)", ROUND05, "g_box"),
                               ("PatchVision-X, part keypoints (round 05)", ROUND05, "g_keypoints"),
                               ("PatchVision-X, boxes and keypoints (round 05)", ROUND05, "g_both"),
                               ("PatchVision-X, boxes, 12 x 12 patches (round 05)", ROUND05, "g_box_p12"),
                               ("PatchVision-X, keypoints, 12 x 12 patches (round 05)", ROUND05, "g_keypoints_p12")):
        value, seeds = best_validation(folder, run)
        rows.append((label, value, None, seeds))
    return rows


def main():
    rows = collect()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 160,
                         "savefig.bbox": "tight", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    y = list(range(len(rows)))[::-1]
    ax.barh(y, [row[1] for row in rows], height=0.5, color=[BLUE if row[2] is None else GRAY for row in rows])
    for yi, (label, val, test, seeds) in zip(y, rows):
        note = f"test {test:.2f}" if test is not None else f"not tested, {seeds} seed{'s' if seeds > 1 else ''}"
        ax.text(val + 0.4, yi, f"{val:.1f}", va="center", fontweight="bold")
        ax.text(val + 3.0, yi, note, va="center", color=MUTED, fontsize=8.5)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.set_xlim(35, 75)
    ax.set_xlabel("Best validation top-1 (%), the same 600 photos for every run")
    ax.set_title("Every final run on one scale", loc="left", fontweight="bold", fontsize=12, pad=26)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["Rounds 01 to 04: also evaluated on the test set", "Round 05: validation only"], frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5, borderaxespad=0.2)
    fig.text(0.01, -0.02, "Bars start at 35 %. Round 05 values are means over the seeds run. Validation is 3 photos per "
             "species, so each value has a standard error of about 2 points.", color=MUTED, fontsize=8.5)
    out = ROOT / "assets" / "figures" / "16_all_final_runs_validation.png"
    fig.savefig(out)
    lines = ["| Run | Best validation top-1 | Test top-1 | Seeds |", "|---|---|---|---|"]
    lines += [f"| {label} | {val:.2f} % | {f'{test:.2f} %' if test is not None else 'not evaluated'} | {seeds} |"
              for label, val, test, seeds in rows]
    (ROOT / "assets" / "tables" / "final_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"written {out}")


if __name__ == "__main__":
    main()
