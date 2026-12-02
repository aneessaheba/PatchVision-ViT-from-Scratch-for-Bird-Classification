"""Inference-only check of what the DINO step learned (no training). Run from inside 04_self_supervised_learning/:

    python docs/analyze_features.py

For several PatchVision-X backbones it extracts the 256-number feature of every training and validation photo and measures:
  * kNN top-1 on the 600 validation photos (20 nearest training photos vote; the same test as during DINO)
  * how different the features of different photos are (mean cosine similarity between photos; 1.0 = all identical)
  * effective rank of the features (how many of the 256 directions are really used)
Backbones: random weights (the start of round 03), DINO teacher after 50..300 epochs, the round-03 model and the
round-04 model after supervised training. Writes docs/tables/feature_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

from ssl_pretrain import CUBImages, ROOT  # noqa: E402
from pvx.config import PRETRAIN_DIR  # noqa: E402
from patchvision.config import ModelConfig, PathsConfig  # noqa: E402
from patchvision.data import load_data_info  # noqa: E402
from patchvision.models import PatchVisionX  # noqa: E402
from patchvision.utils import seed_everything  # noqa: E402

PVX = HERE.parent
SSL_DIR = HERE / PRETRAIN_DIR
R03 = PVX / "03_autoaug_mixup_regularization" / "results" / "patchvision_x" / "r8_mixup_cutmix" / "seed42" / "best_model.pt"
R04 = HERE / "results" / "patchvision_x" / "r8_mixup_cutmix_dino" / "seed42" / "best_model.pt"


def net():
    m = PatchVisionX(ModelConfig())
    m.head = nn.Identity()
    return m


def load(state):
    m = net()
    state = {k: v for k, v in state.items() if not k.startswith("head.")}
    missing, unexpected = m.load_state_dict(state, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    return m


@torch.no_grad()
def features(model, csv_path, info, dev):
    tf = T.Compose([T.Resize((224, 224), antialias=True), T.ToImage(), T.ToDtype(torch.float32, scale=True),
                    T.Normalize(info.mean, info.std)])
    dl = DataLoader(CUBImages(csv_path, info.cub_root, tf), batch_size=128, num_workers=6)
    model.eval().to(dev)
    fs, ys = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fs.append(model(x.to(dev))[0].float())
        ys.append(y.to(dev))
    return torch.cat(fs), torch.cat(ys)


def measure(name, model, info, dev):
    ftr, ytr = features(model, info.train_csv, info, dev)
    fva, yva = features(model, info.val_csv, info, dev)
    ntr, nva = F.normalize(ftr, dim=-1), F.normalize(fva, dim=-1)
    top, idx = (nva @ ntr.T).topk(20, dim=1)
    votes = torch.zeros(len(nva), 200, device=dev).scatter_add_(1, ytr[idx], (top / 0.07).exp())
    knn = (votes.argmax(1) == yva).float().mean().item() * 100
    s = nva @ nva.T
    n = len(nva)
    cos = ((s.sum() - n) / (n * n - n)).item()
    sv = torch.linalg.svdvals(fva - fva.mean(0))
    p = sv / sv.sum()
    erank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    print(f"{name:28s} kNN {knn:5.2f} %  mean cos {cos:.3f}  effective rank {erank:6.1f}", flush=True)
    return {"backbone": name, "knn_top1": knn, "mean_cosine": cos, "effective_rank": erank}


def main():
    dev = torch.device("cuda")
    info = load_data_info(PathsConfig(root=str(ROOT)))
    rows = []
    seed_everything(42)
    rows.append(measure("random weights", net(), info, dev))
    for e in (50, 100, 150, 200, 250, 300):
        st = torch.load(SSL_DIR / f"backbone_epoch{e:03d}.pt", map_location="cpu", weights_only=True)
        rows.append(measure(f"DINO epoch {e}", load(st), info, dev))
    for name, p in (("round 03 (supervised)", R03), ("round 04 (DINO + supervised)", R04)):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        rows.append(measure(name, load(ck["state"]), info, dev))
    out = HERE / "docs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "feature_check.csv", index=False)
    print("wrote", out / "feature_check.csv")


if __name__ == "__main__":
    main()
