import numpy as np

from src.reliability import calibrated_probability, ece_brier, fit_calibrator


def test_platt_calibration_is_fitted_and_ordered_on_synthetic_data():
    scores = np.array([-0.9, -0.7, -0.4, -0.2, 0.2, 0.4, 0.7, 0.9])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    calibrator = fit_calibrator(scores, labels, method="platt")
    probabilities = calibrated_probability(calibrator, scores)
    report = ece_brier(probabilities, labels)
    assert np.all(np.diff(probabilities) > 0)
    assert 0 <= report["brier"] <= 1
    assert 0 <= report["ece"] <= 1
