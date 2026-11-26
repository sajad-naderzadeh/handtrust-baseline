import numpy as np

from src.evaluate import sample_pairs, validation_threshold, verification_metrics


def test_verification_metrics_on_perfectly_separated_scores():
    scores = np.array([0.95, 0.80, 0.20, 0.05])
    labels = np.array([1, 1, 0, 0])
    metrics = verification_metrics(scores, labels)
    assert metrics["eer"] == 0.0
    assert metrics["fnmr_at_fmr_0.01"] == 0.0
    assert metrics["fnmr_at_fmr_0.001"] == 0.0


def test_pair_sampling_is_deterministic():
    embeddings = np.eye(6, dtype=float)
    labels = np.array([0, 0, 1, 1, 2, 2])
    one = sample_pairs(embeddings, labels, genuine_per_id=1, impostors=4, seed=3, return_pairs=True)
    two = sample_pairs(embeddings, labels, genuine_per_id=1, impostors=4, seed=3, return_pairs=True)
    assert np.array_equal(one[0], two[0])
    assert np.array_equal(one[1], two[1])
    assert one[2] == two[2]


def test_threshold_is_selected_from_validation_eer_not_genuine_median():
    scores = np.array([0.95, 0.80, 0.40, 0.10])
    labels = np.array([1, 1, 0, 0])
    threshold, report = validation_threshold(scores, labels, "eer")
    assert threshold <= 0.80
    assert report["validation_fnmr"] == 0.0
