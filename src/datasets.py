"""Palm ROI datasets and deterministic transform builders."""
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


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
            files = split["files"][identity] if split else [str(p.relative_to(self.root)) for p in (self.root / identity).rglob("*") if p.is_file()]
            self.samples.extend((self.root / f, self.label_map[identity]) for f in files)
        if not self.samples: raise ValueError("No images found for requested partition.")

    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return (self.transform(image) if self.transform else image), label, str(path)


class CorruptedPalmDataset(PalmDataset):
    """Apply one declared synthetic corruption before normal preprocessing."""
    def __init__(self, *args, corruption, level, **kwargs):
        super().__init__(*args, **kwargs); self.corruption, self.level = corruption, level
    def __getitem__(self, index):
        try:
            from .corruptions import corrupt
        except ImportError:  # direct execution from src/
            from corruptions import corrupt
        path, label = self.samples[index]
        image = corrupt(Image.open(path).convert("RGB"), self.corruption, self.level)
        return (self.transform(image) if self.transform else image), label, str(path)
