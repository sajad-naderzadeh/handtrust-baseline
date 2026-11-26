"""End-to-end smoke test on generated images; no biometric data are used."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image


@pytest.mark.smoke
def test_synthetic_triplet_pipeline(tmp_path):
    root = tmp_path / "synthetic_a"
    rng = np.random.default_rng(5)
    for identity in range(12):
        for image_index in range(6):
            directory = root / f"id_{identity:02d}" / "session_1"
            directory.mkdir(parents=True, exist_ok=True)
            # Identity-specific colour offset makes labels non-degenerate while remaining synthetic.
            pixels = np.clip(rng.normal(100 + identity * 8, 25, (40, 40, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(directory / f"{image_index}.png")

    manifest = tmp_path / "split.json"
    config = {
        "experiment": "synthetic_smoke",
        "seed": 5,
        "data": {"root": str(root), "split_file": str(manifest), "image_size": 32, "min_images_per_identity": 2},
        "model": {"embedding_dim": 16, "pretrained": False},
        "loss": {"name": "triplet", "margin": 0.2},
        "train": {"epochs": 1, "batch_size": 24, "lr": 0.0001, "weight_decay": 0.0, "num_workers": 0, "augmentation": False, "checkpoint": str(tmp_path / "checkpoint.pt")},
        "evaluation": {"pairs_per_identity": 3, "impostor_pairs": 20, "calibration": "platt", "cross_dataset_root": str(tmp_path / "missing_b")},
    }
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config))
    repo = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "src/splits.py", "--root", str(root), "--output", str(manifest), "--seed", "5"], cwd=repo, check=True)
    subprocess.run([sys.executable, "src/train.py", "--config", str(config_path)], cwd=repo, check=True)
    subprocess.run([sys.executable, "src/evaluate.py", "--config", str(config_path)], cwd=repo, check=True)
    result = repo / "results" / "synthetic_smoke" / "metrics.json"
    payload = json.loads(result.read_text())
    assert "eer" in payload["test"]
    assert payload["cross_dataset"]["status"] == "skipped"
