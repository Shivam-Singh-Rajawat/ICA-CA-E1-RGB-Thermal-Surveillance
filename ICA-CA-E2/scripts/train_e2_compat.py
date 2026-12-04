"""ICA-CA E2 training with COCO YOLO11l pretraining and independent RGB/IR branches."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from e2_data import PairedLLVIP, collate_pairs
from e2_model import ICACAE2

ROOT = Path.home() / "ICA-CA-E2"
DATA = Path.home() / "ICA-CA-E1"


def initialize_from_coco(model, weights):
    from ultralytics import YOLO
    assert weights.is_file(), f"Missing COCO weights: {weights}"
    pretrained = YOLO(str(weights)).model
    source, dest = pretrained.state_dict(), model.state_dict()
    matching = {}
    for k, v in source.items():
        if k in dest and dest[k].shape == v.shape:
            matching[k] = v
    rgb = len(matching)
    for k, v in dest.items():
        if k.startswith("thermal_backbone."):
            src = "model." + k[len("thermal_backbone."):]
            if src in source and source[src].shape == v.shape:
                matching[k] = source[src]
    thermal = len(matching) - rgb
    assert rgb > 100 and thermal > 50, (rgb, thermal)
    model.load_state_dict(matching, strict=False)
    del pretrained
    print(f"COCO initialization loaded: {rgb} RGB/neck tensors, {thermal} thermal backbone tensors", flush=True)


def save_checkpoint(out, model, optim, epoch, steps, hparams):
    tmp = out / "last.pt.tmp"
    ckpt = {"epoch": epoch, "global_steps": steps, "model": model.state_dict(),
            "optimizer": optim.state_dict(), "args": hparams}
    torch.save(ckpt, tmp)
    os.replace(tmp, out / "last.pt")
    if (epoch + 1) % 10 == 0:
        torch.save({"epoch": epoch, "model": model.state_dict(), "args": hparams},
                   out / f"epoch_{epoch + 1:03d}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0, help="0 trains complete epoch")
    p.add_argument("--out", type=Path, default=ROOT / "results/e2_rca")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-rca", action="store_true")
    a = p.parse_args()
    if a.batch < 1 or a.epochs < 1 or a.accumulate < 1 or a.workers < 0:
        p.error("Invalid training parameters")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    if a.device == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable"
        assert torch.cuda.device_count() == 1 or __import__("os").environ.get("E2_SHARED_VISIBILITY_APPROVED") == "1", "GPU allocation not isolated: aborting"
        print("CUDA DEVICE", torch.cuda.get_device_name(0), flush=True)
        print("CUDA VISIBLE", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    ds = PairedLLVIP(DATA, "train", size=640, flip_prob=0.5)
    assert len(ds) == 10823, f"Unexpected training split: {len(ds)}"
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=(a.device == "cuda"), collate_fn=collate_pairs,
                        drop_last=False)
    model = ICACAE2(rca=not a.no_rca)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.001)
    resume_path = a.out / "last.pt"
    start_epoch = 0
    steps = 0
    if a.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        steps = int(ckpt.get("global_steps", 0))
        del ckpt
        print(f"RESUMED from epoch {start_epoch}", flush=True)
    else:
        if resume_path.exists():
            raise RuntimeError("Existing last.pt: use --resume or a new output directory")
        initialize_from_coco(model, ROOT / "checkpoints/yolo11l.pt")
    model.to(device)
    if a.resume:
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
    print(f"MODEL PARAMS {sum(x.numel() for x in model.parameters())}", flush=True)
    print(f"DATASET {len(ds)}  BATCH {a.batch}  ACCUMULATE {a.accumulate}", flush=True)
    hparams = vars(a).copy()
    hparams["out"] = str(a.out)
    (a.out / "run_config.json").write_text(json.dumps(hparams, indent=2))
    for epoch in range(start_epoch, a.epochs):
        model.train()
        epoch_loss = 0.0
        observed = 0
        since = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        nsteps = min(len(loader), a.max_steps) if a.max_steps else len(loader)
        for i, batch in enumerate(loader):
            if i >= nsteps:
                break
            tensors = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                       for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(a.device == "cuda")):
                loss, _ = model.loss(tensors)
                loss = loss.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {i}")
            (loss / a.accumulate).backward()
            if (i + 1) % a.accumulate == 0 or (i + 1) == nsteps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            epoch_loss += float(loss.detach())
            observed += 1
            if (i + 1) % 100 == 0 or i + 1 == nsteps:
                print(f"EPOCH={epoch + 1} batch={i + 1}/{nsteps} loss={epoch_loss / observed:.5f} "
                      f"wall_s={time.monotonic() - since:.1f}", flush=True)
        assert observed > 0
        save_checkpoint(a.out, model, optimizer, epoch, steps, hparams)
        with (a.out / "train_loss.csv").open("a") as f:
            f.write(f"{epoch + 1},{epoch_loss/observed:.7f},{observed},{steps}\n")
        print(f"EPOCH_FINISHED {epoch+1}/{a.epochs} LAST_CHECKPOINT={a.out / 'last.pt'}", flush=True)
    print("TRAINING_COMPLETE; evaluation still required", flush=True)


if __name__ == "__main__":
    main()
