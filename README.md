# HandTrust Baseline

Reproducible palmprint verification baseline with robustness and reliability analysis. Part of the preliminary HandTrust-AI research concept: trustworthy hand biometrics under identity-preserving variations.

> This is an evaluation baseline, not a proposed method. It makes no claim of state-of-the-art performance. Populate reported numbers only after running the specified experiments.

## Questions

1. How well does a standard embedding model verify identity on identity-disjoint splits?
2. How much does performance drop under controlled image corruptions and on an unseen dataset?
3. Do model scores predict errors, and does abstention reduce risk?

## Data and scope

Use dataset A for training, validation, and test; use dataset B only for cross-dataset testing without fine-tuning. Candidate sources include PolyU, CASIA, IIT Delhi, Tongji, and 11k Hands, but access terms can change and may require formal permission. Verify the current licence, consent constraints, and intended-use conditions directly with the data owner before downloading. No data are versioned here; see [data/README.md](data/README.md).

The expected input is a pre-cropped palm ROI arranged by identity (optional session subfolders). Split generation creates a seed-pinned JSON manifest with disjoint identities. If session separation is required by the selected dataset, arrange sessions explicitly and extend the split policy before running; do not silently mix them across evaluation roles.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/splits.py --root data/dataset_a --output data/splits/dataset_a_seed2026.json --seed 2026
python src/train.py --config configs/triplet.yaml
python src/evaluate.py --config configs/triplet.yaml
```

Run the ArcFace comparison with `configs/arcface.yaml`. Change `augmentation` to `false` for the paired augmentation ablation. Outputs are written to `results/<experiment>/`:

- `metrics.json`: EER, FNMR at FMR 1% and 0.1%, calibration (ECE/Brier), score- and quality-based risk–coverage, corruption rows, and cross-dataset result.
- `corruptions.csv`: EER and ΔEER for each corruption and severity 1–3.
- `det.png` and `scores.png`: DET and genuine/impostor score distributions.

## Protocol

- **Model:** ImageNet-pretrained ResNet-18 with a 128-dimensional L2-normalised embedding and cosine similarity.
- **Loss comparison:** batch-hard Triplet versus ArcFace angular-margin classification.
- **Splits:** identity-disjoint, deterministic seed, stored manifest. Do not tune threshold, calibrator, or model on test pairs.
- **Training selection:** batch-hard Triplet uses deterministic P×K batches (default 8 identities × 4 images). The best checkpoint is selected by validation EER; each run records its resolved config, git hash, device, and training history.
- **Verification:** sampled genuine/impostor pairs, EER, FNMR@FMR=1%, and FNMR@FMR=0.1%.
- **Robustness:** seven controlled synthetic corruptions at three severities. `ΔEER` uses clean test EER as the reference.
- **Reliability:** Platt or isotonic calibration fitted only on validation pairs; ECE and Brier on test. The default calibration set has balanced genuine/impostor pairs and its reported probability is conditional on that sampling prevalence—it is not a deployment probability. Risk–coverage rejects pairs nearest an EER-derived validation threshold.

The default quality proxy is available in `src/reliability.py` (variance of Laplacian) for a separate low-quality-rejection analysis. Any claim that rejection improves performance must report both retained coverage and risk, and should include failure cases.

`results/` is intentionally ignored because it can contain checkpoints and run artifacts. After a real, documented run, copy only selected figures with their result provenance to `docs/figures/` before embedding them in this README.

## Limitations

See [LIMITATIONS.md](LIMITATIONS.md). In particular, simulated corruptions are not real acquisition shifts, metadata-limited datasets do not support subgroup claims, and this project makes no health inference from hand imagery.
