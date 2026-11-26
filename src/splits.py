"""Create and validate reproducible identity-disjoint data splits."""
import argparse
import json
import random
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover_identities(root: str):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    found = {}
    for identity in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in identity.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            found[identity.name] = [str(p.relative_to(root)) for p in images]
    return found


def make_split(identities, seed=2026, ratios=(0.7, 0.15, 0.15), min_images=2):
    usable = [key for key, files in identities.items() if len(files) >= min_images]
    if len(usable) < 3:
        raise ValueError("Need at least three identities with enough images.")
    rng = random.Random(seed)
    rng.shuffle(usable)
    n = len(usable)
    n_train = max(1, round(n * ratios[0]))
    n_val = max(1, round(n * ratios[1]))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    partitions = {"train": usable[:n_train], "val": usable[n_train:n_train+n_val], "test": usable[n_train+n_val:]}
    assert not (set(partitions["train"]) & set(partitions["val"]))
    assert not (set(partitions["train"]) & set(partitions["test"]))
    assert not (set(partitions["val"]) & set(partitions["test"]))
    return {"seed": seed, "ratios": list(ratios), "identities": partitions,
            "files": {key: identities[key] for key in usable}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-images", type=int, default=2)
    args = parser.parse_args()
    split = make_split(discover_identities(args.root), args.seed, min_images=args.min_images)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2))
    print(f"Wrote {out}: " + ", ".join(f"{k}={len(v)}" for k,v in split['identities'].items()))


if __name__ == "__main__":
    main()
