"""Train an embedding model with deterministic P×K batches and validation selection."""
import argparse
import json
import random
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

try:
    from .datasets import PKBatchSampler, PalmDataset, build_transform
    from .evaluate import embed, sample_pairs, verification_metrics
    from .models import ArcFaceHead, PalmEmbedder, batch_hard_triplet
except ImportError:  # direct execution: python src/train.py
    from datasets import PKBatchSampler, PalmDataset, build_transform
    from evaluate import embed, sample_pairs, verification_metrics
    from models import ArcFaceHead, PalmEmbedder, batch_hard_triplet


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def git_commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.inference_mode()
def validation_eer(model, dataset, pairs_per_identity, impostor_pairs, seed):
    scores, labels = sample_pairs(*embed(model, dataset), pairs_per_identity, impostor_pairs, seed)
    return verification_metrics(scores, labels)["eer"]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text()); seed_everything(cfg["seed"])
    requested_device = cfg["train"].get("device", "auto")
    device = torch.device("cuda" if requested_device == "auto" and torch.cuda.is_available() else ("cpu" if requested_device == "auto" else requested_device))
    d, t, ev = cfg["data"], cfg["train"], cfg["evaluation"]
    train_ds = PalmDataset(d["root"], d["split_file"], "train", build_transform(d["image_size"], t["augmentation"]))
    val_ds = PalmDataset(d["root"], d["split_file"], "val", build_transform(d["image_size"]))
    p, k = t.get("identities_per_batch", 8), t.get("samples_per_identity", 4)
    sampler = PKBatchSampler([label for _, label in train_ds.samples], p, k, cfg["seed"])
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=t["num_workers"], pin_memory=device.type == "cuda")
    model = PalmEmbedder(cfg["model"]["embedding_dim"], cfg["model"]["pretrained"]).to(device)
    arcface = None
    if cfg["loss"]["name"] == "arcface":
        arcface = ArcFaceHead(cfg["model"]["embedding_dim"], len(train_ds.label_map), cfg["loss"]["margin"], cfg["loss"]["scale"]).to(device)
    params = list(model.parameters()) + (list(arcface.parameters()) if arcface else [])
    optimizer = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    checkpoint = Path(t["checkpoint"]); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path("results") / cfg["experiment"]; run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metadata = {"git_commit": git_commit_hash(), "device": str(device), "seed": cfg["seed"], "batch_structure": f"{p} identities x {k} images"}
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    best_eer, best_epoch, stale_epochs, history = float("inf"), 0, 0, []
    patience = t.get("early_stopping_patience")
    for epoch in range(1, t["epochs"] + 1):
        sampler.set_epoch(epoch); model.train(); total = 0.0
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device); emb = model(images)
            loss = nn.functional.cross_entropy(arcface(emb, labels), labels) if arcface else batch_hard_triplet(emb, labels, cfg["loss"]["margin"])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += loss.item() * len(labels)
        val_eer = validation_eer(model, val_ds, ev["pairs_per_identity"], ev["impostor_pairs"], cfg["seed"])
        record = {"epoch": epoch, "train_loss": total / len(train_ds), "validation_eer": val_eer}; history.append(record)
        print(f"epoch={epoch} loss={record['train_loss']:.5f} val_eer={val_eer:.5f}")
        if val_eer < best_eer:
            best_eer, best_epoch, stale_epochs = val_eer, epoch, 0
            torch.save({"model": model.state_dict(), "arcface": arcface.state_dict() if arcface else None, "config": cfg, "labels": train_ds.label_map, "epoch": epoch, "validation_eer": val_eer, "git_commit": metadata["git_commit"]}, checkpoint)
        else:
            stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}"); break
    (run_dir / "training_history.json").write_text(json.dumps({"best_epoch": best_epoch, "best_validation_eer": best_eer, "history": history}, indent=2))
    plt.figure(); plt.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train loss"); plt.plot([row["epoch"] for row in history], [row["validation_eer"] for row in history], label="validation EER"); plt.xlabel("epoch"); plt.legend(); plt.savefig(run_dir / "training.png", dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved best checkpoint {checkpoint} (epoch={best_epoch}, val_eer={best_eer:.5f})")


if __name__ == "__main__": main()
