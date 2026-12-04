"""Experiment definition for round 03 of PatchVision-X: round 02's winning regularizers WITH Mixup/CutMix back on.

Why: round 01 showed Mixup/CutMix is worth about 3 points for PatchVision-X (E4, 53.00 % test), round 02 showed that
drop-path 0.4 + label smoothing 0.2 + weight decay 0.2 are worth about 3 points without it (r8, 50.05 %). This round
combines the two.

The run (`r8_mixup_cutmix`) = round 01 `full` (model, extras, optimizer, schedule) with:
    * augmentation `auto` (as in E4 and round 02)
    * Mixup/CutMix ON (as in round 01 and E4; off in round 02)
    * early stopping OFF: 300 epochs (as in E4 and round 02)
    * drop-path 0.4, label smoothing 0.2, weight decay 0.2 (round 02's r8 winners)
So it differs from E4 only in drop-path (0.3 -> 0.4), label smoothing (0.1 -> 0.2) and weight decay (0.05 -> 0.2),
and from round 02's r8 only in Mixup/CutMix (off -> on).
Kept from round 01 `full`: LFE + multi-scale heads + sparse gate; bird-box loss (0.1), flip-consistency loss,
box-guided crop (30 %), EMA 0.999; AdamW 5e-4, batch 64, 10 warm-up epochs + cosine, grad-clip 1.0, bf16; best epoch
chosen on VALIDATION top-1. Trainer: Vision_Transformer/patchvision/engine.py (SAM off).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from . import _pv  # noqa: F401
from patchvision.config import ExperimentConfig, ModelConfig, PathsConfig, TrainConfig, _build  # noqa: E402,F401

MODEL = "patchvision_x"


@dataclass
class PVXTrainConfig(TrainConfig):
    """Round 01's TrainConfig plus the SAM switch (off here; kept so the configs match round 02's)."""
    use_sam: bool = False
    sam_rho: float = 0.05


# round 01 `full` = the dataclass defaults (Mixup/CutMix on by default); round 03 changes only these
BASE_TRAIN: Dict[str, Any] = {"aug_tier": "auto", "use_mixup_cutmix": True, "early_stop_patience": 0}

RUNS: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {
    "r8_mixup_cutmix": ({"drop_path": 0.4}, {"label_smoothing": 0.2, "weight_decay": 0.2}),
}


def get_experiment(run: str, seed: int = 42) -> ExperimentConfig:
    """e.g. get_experiment("r8_mixup_cutmix"). Saved under results/patchvision_x/<run>/seed<seed>/."""
    if run not in RUNS:
        raise KeyError(f"unknown run {run!r}. Available: {list(RUNS)}")
    m_run, t_run = copy.deepcopy(RUNS[run])
    return ExperimentConfig(name=f"{MODEL}/{run}", seed=seed, model=_build(ModelConfig, m_run),
                            train=_build(PVXTrainConfig, {**BASE_TRAIN, **t_run}))
