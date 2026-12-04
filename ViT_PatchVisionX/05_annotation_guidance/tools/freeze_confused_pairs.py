"""Freezes the confused-pair list of docs/PROTOCOL.md, section 3, from VALIDATION confusion matrices only.

The list is the most confused species pairs of the box-only ViT (g_box), summed over its seeds. Run it once, before
any test evaluation, and record the list size in the protocol's deviation log.

Run from inside ViT_PatchVisionX/05_annotation_guidance/:
    python tools/freeze_confused_pairs.py --seeds 42 43 44 --count 20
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

from patchvision.stats import freeze_confused_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="g_box")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--val-csv", default=str(REPO / "DataPreprocessing_Results" / "val.csv"))
    parser.add_argument("--out", default=str(REPO / "docs" / "confused_pairs.json"))
    parser.add_argument("--force", action="store_true", help="replace a list that is already frozen")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} is already frozen. The protocol fixes this list once; use --force only to correct a bug.")
    files = [HERE / "results" / args.run / f"seed{seed}" / "best_val_confusion.npy" for seed in args.seeds]
    absent = [str(f) for f in files if not f.exists()]
    if absent:
        raise SystemExit("Missing validation confusion matrices:\n  " + "\n  ".join(absent))
    names = pd.read_csv(args.val_csv).drop_duplicates("label").sort_values("label")["class_name"].tolist()
    pairs = freeze_confused_pairs([np.load(f) for f in files], args.count)
    out.write_text(json.dumps({"source": f"{args.run}, validation, seeds {args.seeds}", "count": len(pairs),
                               "pairs": pairs, "names": [[names[i], names[j]] for i, j in pairs]}, indent=2) + "\n")
    for i, j in pairs:
        print(f"{names[i]}  <->  {names[j]}")
    print(f"{len(pairs)} pairs written to {out}")


if __name__ == "__main__":
    main()
