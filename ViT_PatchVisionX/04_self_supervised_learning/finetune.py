"""Step 2 of round 04: supervised training of PatchVision-X with the round-03 recipe, starting from the DINO weights.

    python finetune.py                      # uses results/ssl_dino/seed42/backbone_final.pt
    python finetune.py --backbone <path>    # another pretrained backbone

Everything is identical to round 03 (`r8_mixup_cutmix`), except that the network does NOT start from random
numbers: every weight except the species head is copied from the DINO teacher. Results go to
results/patchvision_x/r8_mixup_cutmix_dino/seed42/ (the same files as every other round).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from pvx.config import PRETRAIN_DIR, PathsConfig, get_experiment  # noqa: E402
import patchvision.engine as engine  # noqa: E402
from patchvision.experiment import run_experiment  # noqa: E402
from patchvision.models import build_model  # noqa: E402

RESULTS = "ViT_PatchVisionX/04_self_supervised_learning/results"


def make_builder(backbone_path: Path):
    state = torch.load(backbone_path, map_location="cpu", weights_only=True)

    def build_pretrained(mc):
        model = build_model(mc)
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys in the pretrained backbone: {unexpected}"
        assert set(missing) <= {"head.weight", "head.bias"}, f"weights missing from the backbone: {missing}"
        print(f"[round 04] started from DINO weights {backbone_path} ({len(state)} tensors; new species head: "
              f"{sorted(missing)})", flush=True)
        return model

    return build_pretrained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=str(HERE / PRETRAIN_DIR / "backbone_final.pt"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    engine.build_model = make_builder(Path(args.backbone))      # the trainer builds the model through this name
    paths = PathsConfig(root=str(ROOT), results_dir=RESULTS)
    return run_experiment(get_experiment("r8_mixup_cutmix_dino", args.seed), paths, num_workers=6,
                          step_print_every=1, resume=True, run_test=True)


if __name__ == "__main__":
    main()
