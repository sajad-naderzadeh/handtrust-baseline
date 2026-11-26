"""Palm ROI datasets and deterministic transform builders."""
import json
import hashlib
import math
import random
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_transform(image_size=224, train=False):
    steps = []
    if train:
        steps += [transforms.RandomApply([transforms.ColorJitter(0.15, 0.15)], p=0.5),
                  transforms.RandomAffine(5, translate=(0.03, 0.03)),
                  transforms.RandomApply([transforms.GaussianBlur(3)], p=0.15)]
    steps += [transforms.Resize((image_size, image_size)), transforms.ToTensor(),
              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return transforms.Compose(steps)


class PalmDataset(Dataset):
    def __init__(self, root, split_file=None, partition=None, transform=None):
        self.root, self.transform = Path(root), transform
        split = json.loads(Path(split_file).read_text()) if split_file else None
        ids = split["identities"][partition] if split and partition else sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.label_map = {identity: i for i, identity in enumerate(ids)}
        self.samples = []
        for identity in ids:
            files = split["files"][identity] if split else [str(p.relative_to(self.root)) for p in (self.root / identity).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            self.samples.extend((self.root / f, self.label_map[identity]) for f in files)
        if not self.samples: raise ValueError("No images found for requested partition.")

    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return (self.transform(image) if self.transform else image), label, str(path)


class CorruptedPalmDataset(PalmDataset):
    """Apply one declared synthetic corruption before normal preprocessing."""
    def __init__(self, *args, corruption, level, base_seed=2026, **kwargs):
        super().__init__(*args, **kwargs); self.corruption, self.level, self.base_seed = corruption, level, base_seed
    def __getitem__(self, index):
        try:
            from .corruptions import corrupt
        except ImportError:  # direct execution from src/
            from corruptions import corrupt
        path, label = self.samples[index]
        token = f"{self.base_seed}|{path}|{self.corruption}|{self.level}".encode()
        seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
        image = corrupt(Image.open(path).convert("RGB"), self.corruption, self.level, np.random.default_rng(seed))
        return (self.transform(image) if self.transform else image), label, str(path)


class PKBatchSampler:
    """Deterministic P-identity × K-image batches for batch-hard triplet loss."""
    def __init__(self, labels, identities_per_batch, samples_per_identity, seed=2026):
        self.labels = list(labels)
        self.p, self.k, self.seed, self.epoch = identities_per_batch, samples_per_identity, seed, 0
        if self.p < 2 or self.k < 2: raise ValueError("P×K sampling needs at least two identities and two samples per identity.")
        self.by_label = {}
        for index, label in enumerate(self.labels): self.by_label.setdefault(label, []).append(index)
        if len(self.by_label) < self.p: raise ValueError("Not enough identities for identities_per_batch.")
        if any(len(indices) < 2 for indices in self.by_label.values()): raise ValueError("Every training identity needs at least two images.")
        self.batches = max(1, math.ceil(len(self.labels) / (self.p * self.k)))

    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return self.batches
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        identities = list(self.by_label)
        for _ in range(self.batches):
            selected = rng.sample(identities, self.p)
            batch = []
            for label in selected:
                choices = self.by_label[label]
                batch.extend(rng.sample(choices, self.k) if len(choices) >= self.k else rng.choices(choices, k=self.k))
            rng.shuffle(batch)
            yield batch
