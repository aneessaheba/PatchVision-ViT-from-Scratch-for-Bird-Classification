"""The final comparison in docs/PROTOCOL.md, sections 3 and 6. Reads finished test evaluations only.

Run from inside ViT_PatchVisionX/05_annotation_guidance/, after the final runs were made with --final-test:
    python tools/final_report.py
    python tools/final_report.py --cnn cnn_small_r2 --cnn-guided cnn_small_r2_guided --out results/final_report.md

Primary comparisons, with a Holm correction across them:
    P1  ViT with keypoints  vs  ViT with boxes
    P2  ViT with boxes      vs  ViT without annotations
    P3  ViT without annotations  vs  CNN without annotations
    P4  ViT with boxes      vs  CNN with boxes
A comparison counts as a claim only if every seed agrees in direction and the adjusted p-value is below 0.05.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # ViT_PatchVisionX/05_annotation_guidance/
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "Vision_Transformer"))   # the shared patchvision package

from patchvision import stats

VIT_RESULTS = HERE / "results"
CNN_RESULTS = REPO / "CNN_Baseline" / "03_protocol_references" / "results"


def run_dirs(name, seeds):
    root = CNN_RESULTS if (CNN_RESULTS / name).is_dir() and not (VIT_RESULTS / name).is_dir() else VIT_RESULTS
    return [root / name / f"seed{seed}" for seed in seeds]


def missing_runs(names, seeds):
    return [str(d.relative_to(REPO)) for name in names for d in run_dirs(name, seeds)
            if not (d / "test_predictions.csv").exists()]


def build_report(args) -> str:
    seeds = args.seeds
    class_names = (pd.read_csv(args.test_csv).drop_duplicates("label").sort_values("label")["class_name"].tolist())
    primary = {"P1 keypoints vs boxes (ViT)": (args.vit_keypoints, args.vit_box),
               "P2 boxes vs none (ViT)": (args.vit_box, args.vit_none),
               "P3 ViT vs CNN, no annotations": (args.vit_none, args.cnn),
               "P4 ViT vs CNN, with boxes": (args.vit_box, args.cnn_guided)}
    configs = list(dict.fromkeys([args.vit_none, args.vit_box, args.vit_keypoints, args.cnn, args.cnn_guided,
                                  *args.descriptive]))
    absent = missing_runs(configs, seeds)
    if absent:
        raise SystemExit("These runs have no test evaluation yet (train.py <name> <seed> --final-test):\n  "
                         + "\n  ".join(absent))

    pairs = json.loads(Path(args.pairs).read_text())["pairs"] if Path(args.pairs).exists() else None
    lines = ["# Final comparison", "",
             f"Seeds {', '.join(map(str, seeds))}. Test set of {len(pd.read_csv(args.test_csv)):,} images. "
             f"Paired bootstrap with {args.resamples:,} resamples.", "",
             "## Accuracy and look-alike species", "",
             "| Configuration | Test top-1, mean ± std | Per seed | Within-group accuracy | Within-group confusion | "
             "Confused pairs |", "|---|---|---|---|---|---|"]
    for name in configs:
        dirs = run_dirs(name, seeds)
        acc, alike = stats.accuracy_summary(dirs), stats.look_alike_summary(dirs, class_names)
        confused = "not frozen"
        if pairs is not None:
            confused = f"{np.mean([stats.confused_pair_rate(np.load(d / 'test_confusion_matrix.npy'), pairs) for d in dirs]):.2f}"
        lines.append(f"| `{name}` | {acc['mean']:.2f} ± {acc['std']:.2f} | "
                     f"{', '.join(f'{a:.2f}' for a in acc['per_seed'])} | {alike['within_group_accuracy']:.2f} | "
                     f"{alike['within_group_confusion']:.2f} | {confused} |")

    results = stats.apply_claim_rule({label: stats.compare(run_dirs(a, seeds), run_dirs(b, seeds), args.resamples)
                                      for label, (a, b) in primary.items()})
    lines += ["", "## Primary comparisons", "",
              "| Comparison | Difference (points) | 95 % interval | Per seed | Same direction | p | Holm p | Claim |",
              "|---|---|---|---|---|---|---|---|"]
    for label, r in results.items():
        lines.append(f"| {label} | {r['difference']:+.2f} | {r['ci_low']:+.2f} to {r['ci_high']:+.2f} | "
                     f"{', '.join(f'{d:+.2f}' for d in r['per_seed'])} | {'yes' if r['same_direction'] else 'no'} | "
                     f"{r['p_value']:.4f} | {r['p_holm']:.4f} | {'**yes**' if r['claim'] else 'no'} |")
    lines += ["", "## Exact paired test for each seed (supporting detail)", "",
              "| Comparison | Seed | Only first right | Only second right | p |", "|---|---|---|---|---|"]
    for label, r in results.items():
        for seed, m in zip(seeds, r["mcnemar"]):
            lines.append(f"| {label} | {seed} | {m['only_a']} | {m['only_b']} | {m['p_value']:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--vit-none", default="g_none")
    parser.add_argument("--vit-box", default="g_box")
    parser.add_argument("--vit-keypoints", default="g_keypoints")
    parser.add_argument("--cnn", default="cnn_small")
    parser.add_argument("--cnn-guided", default="cnn_small_guided")
    parser.add_argument("--descriptive", nargs="*", default=[], help="more configurations for the accuracy table")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--test-csv", default=str(REPO / "DataPreprocessing_Results" / "test.csv"))
    parser.add_argument("--pairs", default=str(REPO / "docs" / "confused_pairs.json"))
    parser.add_argument("--out", default=str(HERE / "results" / "final_report.md"))
    args = parser.parse_args()
    report = build_report(args)
    Path(args.out).write_text(report)
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
