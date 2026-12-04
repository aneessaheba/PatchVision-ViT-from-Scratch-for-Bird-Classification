"""Step 1 of round 04: self-supervised DINO pretraining of PatchVision-X on the CUB TRAINING photos (no labels).

    python ssl_pretrain.py                 # 300 epochs (pvx/config.py: SSL.epochs), resumes from last.pt
    python ssl_pretrain.py --epochs 2      # quick smoke test into results/ssl_dino_smoke/

Writes results/ssl_dino/seed42/: train_log.txt, history.csv, last.pt (resume), backbone_epochXXX.pt,
backbone_final.pt (the TEACHER network without its species head: the starting point for step 2).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

from pvx.config import PRETRAIN_DIR, SSL, SSLConfig  # noqa: E402
from patchvision.config import ModelConfig, PathsConfig  # noqa: E402
from patchvision.data import load_data_info  # noqa: E402
from patchvision.models import PatchVisionX  # noqa: E402
from patchvision.utils import seed_everything  # noqa: E402


# ------------------------------------------------------------------------------------------------------------
# data: training photos only, several random views per photo
# ------------------------------------------------------------------------------------------------------------
class MultiView:
    def __init__(self, c: SSLConfig, mean, std):
        size = (c.img_size, c.img_size)
        flip_color = [T.RandomHorizontalFlip(0.5),
                      T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                      T.RandomGrayscale(0.2)]
        tail = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
        blur = lambda p: T.RandomApply([T.GaussianBlur(23, sigma=(0.1, 2.0))], p=p)  # noqa: E731
        self.g1 = T.Compose([T.RandomResizedCrop(size, scale=c.global_scale, antialias=True), *flip_color,
                             blur(1.0), *tail])
        self.g2 = T.Compose([T.RandomResizedCrop(size, scale=c.global_scale, antialias=True), *flip_color,
                             blur(0.1), T.RandomSolarize(128, p=0.2), *tail])
        self.loc = T.Compose([T.RandomResizedCrop(size, scale=c.local_scale, antialias=True), *flip_color,
                              blur(0.5), *tail])
        self.n_local = c.n_local

    def __call__(self, img):
        return [self.g1(img), self.g2(img)] + [self.loc(img) for _ in range(self.n_local)]


class CUBImages(Dataset):
    """Images of one split; returns (views or one tensor, label). Labels are only used by the kNN check."""

    def __init__(self, csv_path, cub_root, transform):
        df = pd.read_csv(csv_path)
        self.paths = [Path(cub_root) / str(p).replace("\\", "/").split("CUB_200_2011/", 1)[1] for p in df.filepath]
        self.labels = df.label.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


# ------------------------------------------------------------------------------------------------------------
# model: PatchVision-X backbone (species head removed) + DINO projection head
# ------------------------------------------------------------------------------------------------------------
def backbone(drop_path: float) -> PatchVisionX:
    m = PatchVisionX(ModelConfig(drop_path=drop_path))     # default round-01 architecture, 224 px, 4.27 M
    m.head = nn.Identity()                                  # forward() now returns the 256-d pooled feature
    return m


class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, hidden, bottleneck):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, out_dim, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1.0)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


class Net(nn.Module):
    def __init__(self, c: SSLConfig, drop_path: float):
        super().__init__()
        self.backbone = backbone(drop_path)
        self.head = DINOHead(256, c.out_dim, c.head_hidden, c.head_bottleneck)

    def forward(self, views):
        feats = self.backbone(torch.cat(views))[0]
        return self.head(feats)


class DINOLoss(nn.Module):
    def __init__(self, c: SSLConfig, epochs: int):
        super().__init__()
        self.c = c
        self.register_buffer("center", torch.zeros(1, c.out_dim))
        w = min(c.teacher_temp_warmup, epochs)
        self.t_sched = np.concatenate([np.linspace(c.teacher_temp, c.teacher_temp_end, w),
                                       np.ones(max(0, epochs - w)) * c.teacher_temp_end])

    def forward(self, s_out, t_out, epoch):
        n_views = 2 + self.c.n_local
        s = (s_out / self.c.student_temp).chunk(n_views)
        t_soft = F.softmax((t_out - self.center) / self.t_sched[epoch], dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for i, t in enumerate(t_soft):
            for j in range(n_views):
                if j == i:
                    continue
                total = total + torch.sum(-t * F.log_softmax(s[j], dim=-1), dim=-1).mean()
                n += 1
        with torch.no_grad():
            self.center.mul_(self.c.center_momentum).add_(t_out.mean(0, keepdim=True), alpha=1 - self.c.center_momentum)
            p = t_soft[0]
            entropy = float(-(p * torch.log(p + 1e-12)).sum(-1).mean())
        return total / n, entropy


def cosine(base, final, epochs, steps, warmup_epochs=0, start_warmup=0.0):
    warm = np.linspace(start_warmup, base, warmup_epochs * steps)
    it = np.arange(epochs * steps - len(warm))
    rest = final + 0.5 * (base - final) * (1 + np.cos(np.pi * it / max(1, len(it))))
    return np.concatenate([warm, rest])


# ------------------------------------------------------------------------------------------------------------
# kNN check on validation photos (labels only score it)
# ------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def knn_accuracy(model, info, c, device, workers):
    tf = T.Compose([T.Resize((c.img_size, c.img_size), antialias=True), T.ToImage(),
                    T.ToDtype(torch.float32, scale=True), T.Normalize(info.mean, info.std)])
    model.eval()

    def feats(csv_path):
        dl = DataLoader(CUBImages(csv_path, info.cub_root, tf), batch_size=128, num_workers=workers)
        fs, ys = [], []
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=c.amp):
                f = model(x.to(device, non_blocking=True))[0]
            fs.append(F.normalize(f.float(), dim=-1))
            ys.append(y.to(device))
        return torch.cat(fs), torch.cat(ys)

    ftr, ytr = feats(info.train_csv)
    fva, yva = feats(info.val_csv)
    sim = fva @ ftr.T
    top, idx = sim.topk(c.knn_k, dim=1)
    w = (top / c.knn_temp).exp()
    votes = torch.zeros(len(fva), int(ytr.max()) + 1, device=device)
    votes.scatter_add_(1, ytr[idx], w)
    acc1 = (votes.argmax(1) == yva).float().mean().item() * 100
    nn1 = (ytr[idx[:, 0]] == yva).float().mean().item() * 100
    model.train()
    return acc1, nn1


# ------------------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=SSL.epochs)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    c = SSL
    smoke = args.epochs != SSL.epochs or args.max_steps
    out = HERE / (PRETRAIN_DIR.replace("ssl_dino", "ssl_dino_smoke") if smoke else PRETRAIN_DIR)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_log.txt", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    seed_everything(c.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    info = load_data_info(PathsConfig(root=str(ROOT)))
    ds = CUBImages(info.train_csv, info.cub_root, MultiView(c, info.mean, info.std))
    dl = DataLoader(ds, batch_size=c.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
                    pin_memory=True, persistent_workers=True, prefetch_factor=4)
    steps = len(dl) if not args.max_steps else min(len(dl), args.max_steps)
    epochs = args.epochs

    student = Net(c, c.drop_path).to(device)
    teacher = Net(c, 0.0).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    crit = DINOLoss(c, epochs).to(device)
    decay = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}], lr=c.lr)
    lr_s = cosine(c.lr, c.min_lr, epochs, steps, min(c.warmup_epochs, epochs))
    wd_s = cosine(c.weight_decay, c.weight_decay_end, epochs, steps)
    mom_s = cosine(c.teacher_momentum, 1.0, epochs, steps)

    start, hist_rows = 1, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        crit.load_state_dict(ck["crit"])
        start = ck["epoch"] + 1
        log(f"resumed from {out / 'last.pt'} at epoch {start}")
    n_par = sum(p.numel() for p in student.backbone.parameters()) / 1e6
    if start == 1:
        log(f"RUN PatchVision-X DINO self-supervised pretraining | backbone {n_par:.2f} M params | photos "
            f"{len(ds)} (TRAINING split only, no labels, no boxes) | views per photo 2 global + {c.n_local} local "
            f"(all {c.img_size}px) | batch {c.batch_size} photos | {steps} steps/epoch | {epochs} epochs")
        log("config " + json.dumps({k: v for k, v in vars(c).items()}))
        (out / "config.json").write_text(json.dumps({"ssl": vars(c), "epochs": epochs}, indent=2))

    hist_path = out / "history.csv"
    fields = ["epoch", "loss", "teacher_entropy", "lr", "wd", "teacher_mom", "teacher_temp", "knn_top1", "nn1_top1",
              "sec"]
    if not hist_path.exists():
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    student.train()
    teacher.train()
    for epoch in range(start, epochs + 1):
        e = epoch - 1
        t0, seen, losses, ents = time.time(), 0, [], []
        for s, (views, _) in enumerate(dl):
            if s >= steps:
                break
            it = e * steps + s
            for gi, g in enumerate(opt.param_groups):
                g["lr"] = lr_s[it]
                if gi == 0:
                    g["weight_decay"] = wd_s[it]
            views = [v.to(device, non_blocking=True) for v in views]
            tw = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=c.amp):
                with torch.no_grad():
                    t_out = teacher(views[:2])
                s_out = student(views)
                loss, ent = crit(s_out.float(), t_out.float(), e)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), c.grad_clip)
            if e < c.freeze_last_layer_epochs:
                for n, p in student.named_parameters():
                    if "last" in n:
                        p.grad = None
            opt.step()
            with torch.no_grad():
                m = mom_s[it]
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.mul_(m).add_(ps.detach(), alpha=1 - m)
            torch.cuda.synchronize()
            dt = time.time() - tw
            seen += views[0].shape[0]
            losses.append(loss.item())
            ents.append(ent)
            log(f"[E{epoch:03d}/{epochs} | S{s + 1:03d}/{steps} | g{it + 1:06d}] DINO loss {loss.item():.4f} | "
                f"teacher entropy {ent:.3f} (max {math.log(c.out_dim):.2f}) | lr {lr_s[it]:.3e} | wd {wd_s[it]:.3f} | "
                f"teacher mom {m:.4f} | temp {crit.t_sched[e]:.3f} | gnorm {float(gn):6.3f} | "
                f"{views[0].shape[0] * len(views) / dt:5.0f} views/s | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        sec = time.time() - t0
        knn, nn1 = (float("nan"), float("nan"))
        if epoch % c.knn_every == 0 or epoch == epochs or epoch == 1:
            knn, nn1 = knn_accuracy(teacher.backbone, info, c, device, args.workers)
        row = [epoch, np.mean(losses), np.mean(ents), lr_s[min(e * steps + steps - 1, len(lr_s) - 1)],
               wd_s[min(e * steps + steps - 1, len(wd_s) - 1)], mom_s[min(e * steps + steps - 1, len(mom_s) - 1)],
               crit.t_sched[e], knn, nn1, sec]
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        log(f"=== EPOCH {epoch:03d}/{epochs} | DINO loss {np.mean(losses):.4f} | teacher entropy {np.mean(ents):.3f} | "
            + (f"kNN val top-1 {knn:.2f} % (1-NN {nn1:.2f} %) | " if not math.isnan(knn) else "")
            + f"{sec:.0f} s | ETA {(epochs - epoch) * sec / 3600:.1f} h ===")
        ck = {"epoch": epoch, "student": student.state_dict(), "teacher": teacher.state_dict(),
              "opt": opt.state_dict(), "crit": crit.state_dict()}
        torch.save(ck, out / "last.pt")
        if epoch % c.save_every == 0:
            torch.save(teacher.backbone.state_dict(), out / f"backbone_epoch{epoch:03d}.pt")
    torch.save(teacher.backbone.state_dict(), out / "backbone_final.pt")
    log(f"DONE. teacher backbone saved to {out / 'backbone_final.pt'}")


if __name__ == "__main__":
    main()
