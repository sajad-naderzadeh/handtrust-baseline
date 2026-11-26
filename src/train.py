"""Train an embedding model using batch-hard triplet or ArcFace loss."""
import argparse, random
from pathlib import Path
import numpy as np
import torch, yaml
from torch import nn
from torch.utils.data import DataLoader
try:
    from .datasets import PalmDataset, build_transform
    from .models import PalmEmbedder, ArcFaceHead, batch_hard_triplet
except ImportError:  # direct execution: python src/train.py
    from datasets import PalmDataset, build_transform
    from models import PalmEmbedder, ArcFaceHead, batch_hard_triplet


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config)); seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t = cfg["data"], cfg["train"]
    ds = PalmDataset(d["root"], d["split_file"], "train", build_transform(d["image_size"], t["augmentation"]))
    loader = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"], pin_memory=True)
    model = PalmEmbedder(cfg["model"]["embedding_dim"], cfg["model"]["pretrained"]).to(device)
    arcface = None
    if cfg["loss"]["name"] == "arcface":
        arcface = ArcFaceHead(cfg["model"]["embedding_dim"], len(ds.label_map), cfg["loss"]["margin"], cfg["loss"]["scale"]).to(device)
    params = list(model.parameters()) + (list(arcface.parameters()) if arcface else [])
    optimizer = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    for epoch in range(1, t["epochs"] + 1):
        model.train(); total = 0.0
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device); emb = model(images)
            loss = nn.functional.cross_entropy(arcface(emb, labels), labels) if arcface else batch_hard_triplet(emb, labels, cfg["loss"]["margin"])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += loss.item() * len(labels)
        print(f"epoch={epoch} loss={total / len(ds):.5f}")
    checkpoint = Path(t["checkpoint"]); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg, "labels": ds.label_map}, checkpoint)
    print(f"Saved {checkpoint}")

if __name__ == "__main__": main()
