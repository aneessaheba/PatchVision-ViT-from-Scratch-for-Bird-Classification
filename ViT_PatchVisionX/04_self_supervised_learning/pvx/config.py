"""Settings for round 04 of PatchVision-X (PatchVision-X ONLY; the plain ViT and the CNNs are not part of this round).

Step 1, self-supervised pretraining (DINO, Caron et al., ICCV 2021):
    * data: the 5,394 TRAINING photos only. No species labels, no bird boxes, no validation or test photos.
    * every photo -> 2 large views + 4 small views, all resized to 224 x 224 (PatchVision-X has a fixed 14 x 14 grid)
    * student = PatchVision-X without its species head + a small projection head
    * teacher = a slowly moving average (EMA) of the student; the student must match the teacher's output on
      other views of the same photo
    * progress check only: every 10 epochs a k-nearest-neighbour test on the 600 VALIDATION photos (labels are read
      to score it, never used for training)

Step 2, supervised fine-tuning = round 03's `r8_mixup_cutmix` recipe EXACTLY, but the network starts from the
DINO teacher weights instead of random numbers. So the only difference from round 03 is the starting point.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from . import _pv  # noqa: F401
from patchvision.config import ExperimentConfig, ModelConfig, PathsConfig, TrainConfig, _build  # noqa: E402,F401

MODEL = "patchvision_x"


@dataclass
class SSLConfig:
    method: str = "dino"
    seed: int = 42
    epochs: int = 300
    batch_size: int = 64                 # photos per step (each photo -> 2 + n_local views)
    n_local: int = 4
    global_scale: Tuple[float, float] = (0.32, 1.0)
    local_scale: Tuple[float, float] = (0.05, 0.32)
    img_size: int = 224
    lr: float = 5e-4                     # peak learning rate (after warm-up)
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    weight_decay: float = 0.04           # cosine 0.04 -> 0.4, as in DINO
    weight_decay_end: float = 0.4
    grad_clip: float = 3.0
    drop_path: float = 0.1               # student only
    out_dim: int = 4096                  # DINO head output size (65,536 in the paper; smaller for 5,394 photos)
    head_hidden: int = 1024
    head_bottleneck: int = 256
    student_temp: float = 0.1
    teacher_temp: float = 0.04           # warmed up to teacher_temp_end over teacher_temp_warmup epochs
    teacher_temp_end: float = 0.07
    teacher_temp_warmup: int = 30
    center_momentum: float = 0.9
    teacher_momentum: float = 0.996      # cosine 0.996 -> 1.0
    freeze_last_layer_epochs: int = 1
    knn_every: int = 10
    knn_k: int = 20
    knn_temp: float = 0.07
    save_every: int = 50
    amp: bool = True


SSL = SSLConfig()
PRETRAIN_DIR = "results/ssl_dino/seed42"           # relative to this folder

# step 2: the round-03 recipe, unchanged
@dataclass
class PVXTrainConfig(TrainConfig):
    use_sam: bool = False
    sam_rho: float = 0.05


BASE_TRAIN: Dict[str, Any] = {"aug_tier": "auto", "use_mixup_cutmix": True, "early_stop_patience": 0}
RUNS: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {
    "r8_mixup_cutmix_dino": ({"drop_path": 0.4}, {"label_smoothing": 0.2, "weight_decay": 0.2}),
}


def get_experiment(run: str = "r8_mixup_cutmix_dino", seed: int = 42) -> ExperimentConfig:
    if run not in RUNS:
        raise KeyError(f"unknown run {run!r}. Available: {list(RUNS)}")
    m_run, t_run = copy.deepcopy(RUNS[run])
    return ExperimentConfig(name=f"{MODEL}/{run}", seed=seed, model=_build(ModelConfig, m_run),
                            train=_build(PVXTrainConfig, {**BASE_TRAIN, **t_run}))
