"""Train one FAS model from a config (PLAN.md PR5 / PR7).

    python -m faceguard.models.liveness.train.train --config <train/configs/b_rgb.yaml> \
        --data cache/celeba --out runs/b_rgb_s0 --seed 0

Writes to ``--out``: ``log.csv`` (per epoch), ``best.pt`` / ``last.pt`` (EMA weights, raw
``state_dict``), ``config.yaml`` (the exact settings used) and ``model.onnx``.

The best epoch is chosen by validation AUC of the SOURCE domain, never by the test set.
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from eval.metrics import roc_curve
from faceguard.models.liveness.train.data.dataset import CropDataset
from faceguard.models.liveness.train.models.build import build_model


def auc_score(scores, labels) -> float:
    fpr, tpr, _ = roc_curve(scores, labels)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


class EMA:
    """Exponential moving average of the weights (and a copy of the BatchNorm buffers)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values(), strict=True):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


def balanced_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Draw real and attack images equally often, and each attack type equally often."""
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    w = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.from_numpy(w), num_samples=len(labels), replacement=True)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device) -> tuple[float, float, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y, _ in loader:
        logits.append(model(x.to(device, non_blocking=True)).reshape(-1).float().cpu())
        labels.append(y)
    z, y = torch.cat(logits).numpy(), torch.cat(labels).numpy().astype(int)
    p = 1 / (1 + np.exp(-z))
    hter_thr = 0.5
    far = float((p[y == 0] >= hter_thr).mean()) if (y == 0).any() else 0.0
    frr = float((p[y == 1] < hter_thr).mean()) if (y == 1).any() else 0.0
    return auc_score(z, y), (far + frr) / 2, z


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="cache folder with manifest_crops.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test: stop early")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. epochs=1 batch_size=8")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for item in args.set:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": args.seed}), encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = cfg.get("input_size", 224)
    common = {"size": size, "seed": args.seed, "datasets": tuple(cfg.get("datasets", ())) or None}
    train_ds = CropDataset(
        args.data, "train", train=True, synth_p=cfg.get("synth_p", 0.0), **common
    )
    val_ds = CropDataset(args.data, "val", train=False, **common)
    print(f"train {len(train_ds)} (real {int(train_ds.labels.sum())})  val {len(val_ds)}")
    workers = cfg.get("workers", 2)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        sampler=balanced_sampler(train_ds.labels),
        num_workers=workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"] * 2, num_workers=workers)

    model = build_model(
        cfg["model"], pretrained=cfg.get("pretrained", True), **cfg.get("model_args", {})
    ).to(device)
    ema = EMA(model, cfg.get("ema_decay", 0.999))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-2))
    total = cfg["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()

    best, step = -1.0, 0
    with (out / "log.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_auc_ema", "val_hter_ema", "seconds"])
        for epoch in range(cfg["epochs"]):
            t0, running, n = time.time(), 0.0, 0
            train_ds.set_epoch(epoch)
            model.train()
            for x, y, _ in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = loss_fn(model(x).reshape(-1), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                ema.update(model)
                running, n, step = running + loss.item() * len(y), n + len(y), step + 1
                if args.max_steps and step >= args.max_steps:
                    break
            auc, hter, _ = evaluate(ema.model.to(device), val_dl, device)
            log.writerow([epoch, running / max(n, 1), auc, hter, round(time.time() - t0, 1)])
            f.flush()
            mean_loss = running / max(n, 1)
            print(f"epoch {epoch}: loss {mean_loss:.4f}  val AUC {auc:.4f} HTER {hter:.4f}")
            torch.save(ema.model.state_dict(), out / "last.pt")
            if auc > best:
                best = auc
                torch.save(ema.model.state_dict(), out / "best.pt")
            if args.max_steps and step >= args.max_steps:
                break
    print(f"best val AUC {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
