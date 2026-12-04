"""Runs everything that is still open in the annotation study, one training after another, on the GPU machine.

Run from inside ViT_PatchVisionX/05_annotation_guidance/:
    python run_queue.py --list              # what is done and what is left, with a time estimate
    python run_queue.py                     # run every open stage in order
    python run_queue.py --stage seeds recipe    # only these stages
    python run_queue.py --dry-run           # print the commands without running them

A finished run is skipped and an interrupted run resumes, so the queue can be stopped and restarted at any time.
Every run here is validation only. The test set is read only by --final-test, which this queue never passes: run the
final evaluation by hand after the configurations are frozen (docs/PROTOCOL.md, section 5).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent       # ViT_PatchVisionX/05_annotation_guidance/
CNN = HERE.parents[1] / "CNN_Baseline" / "03_protocol_references"
VIT_H, P12_H, CNN_H = 2.6, 5.8, 0.8           # hours per run on the RTX 5090, from the finished runs


def vit(names, seeds):
    return [("vit", name, seed) for seed in seeds for name in names]


def cnn(names, seeds):
    return [("cnn", name, seed) for seed in seeds for name in names]


# In order of importance. Each stage is useful on its own.
STAGES = {
    # the three seeds the protocol requires for the main comparisons
    "seeds": vit(["g_none", "g_box", "g_keypoints", "g_both"], [42, 43, 44]),
    # round 03's regularizers with each annotation setting, one seed to screen
    "recipe": vit(["g_none_r3", "g_box_r3", "g_keypoints_r3", "g_both_r3"], [42]),
    # the CNN side of the comparison: round 02's recipe, and bird boxes through class activation maps
    "cnn": cnn(["cnn_small_r2", "cnn_small_guided", "cnn_small_r2_guided"], [42])
           + cnn(["cnn_small", "cnn_small_r2", "cnn_small_guided", "cnn_small_r2_guided"], [43, 44]),
    # finer patches: the two missing settings, then more seeds
    "patches": vit(["g_none_p12", "g_both_p12", "g_keypoints_p12_r3", "g_both_p12_r3"], [42])
               + vit(["g_box_p12", "g_keypoints_p12"], [43, 44]),
    # what each component of the model contributes
    "components": vit(["g_box-lfe", "g_box-multiscale", "g_box-gate", "g_box-bbox", "g_box-boxcrop", "g_box-cons",
                       "g_box-ema", "g_box+abspos"], [42, 43, 44]),
    # the proposal's depth experiment
    "depth": vit(["g_box_d2", "g_box_d4", "g_box_d6"], [42]),
    # how much the annotations matter with fewer training images
    "data": vit(["g_none_n5", "g_box_n5", "g_keypoints_n5", "g_none_n10", "g_box_n10", "g_keypoints_n10"], [42, 43, 44])
            + cnn(["cnn_small_n5", "cnn_small_guided_n5", "cnn_small_n10", "cnn_small_guided_n10"], [42, 43, 44]),
    # keypoint budget on the remaining seeds
    "budget": vit(["g_keypoints_f0.005", "g_keypoints_f0.01", "g_keypoints_f0.05", "g_keypoints_f0.1"], [43, 44]),
}


def run_dir(kind, name, seed):
    return (HERE if kind == "vit" else CNN) / "results" / name / f"seed{seed}"


def finished(kind, name, seed):
    d = run_dir(kind, name, seed)
    return (d / "val_metrics.json").exists() or (d / "test_metrics.json").exists()


def hours(kind, name):
    return CNN_H if kind == "cnn" else (P12_H if "_p12" in name else VIT_H)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    total = 0.0
    for stage in args.stage:
        runs = STAGES[stage]
        todo = [r for r in runs if not finished(*r)]
        left = sum(hours(kind, name) for kind, name, _ in todo)
        total += left
        print(f"\n[{stage}] {len(runs) - len(todo)} of {len(runs)} finished, about {left:.0f} h left")
        for kind, name, seed in runs:
            done = finished(kind, name, seed)
            if args.list:
                print(f"  {'done' if done else 'open':4s}  {name} seed {seed}")
            if done or args.list:
                continue
            command = [sys.executable, "train.py", name, str(seed)]
            folder = HERE if kind == "vit" else CNN
            print(f"  -> ({folder.name}) {' '.join(command[1:])}", flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=folder, check=True)
    print(f"\nAbout {total:.0f} GPU hours left in the selected stages.")


if __name__ == "__main__":
    main()
