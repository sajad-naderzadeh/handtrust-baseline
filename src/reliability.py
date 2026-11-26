"""Calibration, image quality, and verification risk-coverage analyses."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from PIL import Image


def fit_calibrator(scores, labels, method="platt", platt_c=1e6):
    """Fit only on validation pairs.

    The posterior is conditional on the sampled genuine/impostor prevalence;
    it is not a deployment probability unless that prevalence is justified.
    """
    scores, labels = np.asarray(scores), np.asarray(labels)
    if method == "platt": return LogisticRegression(C=platt_c, random_state=0, max_iter=1000).fit(scores[:, None], labels)
    if method == "isotonic": return IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
    raise ValueError("method must be platt or isotonic")

def calibrated_probability(calibrator, scores):
    scores = np.asarray(scores)
    return calibrator.predict_proba(scores[:, None])[:, 1] if hasattr(calibrator, "predict_proba") else calibrator.predict(scores)

def ece_brier(probabilities, labels, bins=10):
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    frac_pos, mean_pred = calibration_curve(labels, probabilities, n_bins=bins, strategy="uniform")
    # Equal-width bin ECE, including empty bins as zero contribution.
    index = np.minimum((probabilities * bins).astype(int), bins - 1)
    ece = sum(abs(probabilities[index == b].mean() - labels[index == b].mean()) * (index == b).mean() for b in range(bins) if (index == b).any())
    return {"ece": float(ece), "brier": float(np.mean((probabilities-labels)**2)), "curve": {"mean_probability": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}}

def laplacian_variance(image: Image.Image):
    a = np.asarray(image.convert("L"), dtype=float)
    lap = -4*a + np.roll(a,1,0)+np.roll(a,-1,0)+np.roll(a,1,1)+np.roll(a,-1,1)
    return float(lap.var())

def risk_coverage(scores, labels, threshold):
    """Reject most boundary-near pairs; labels use 1=genuine, 0=impostor."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    uncertainty = np.abs(scores - threshold)
    rows = []
    for coverage in np.linspace(.1, 1, 10):
        keep = uncertainty >= np.quantile(uncertainty, 1-coverage)
        prediction = scores[keep] >= threshold
        rows.append({"coverage": float(keep.mean()), "risk": float((prediction != labels[keep]).mean())})
    return rows


def quality_risk_coverage(scores, labels, qualities, threshold):
    """Keep highest-quality pairs and report their decision error and coverage."""
    scores, labels, qualities = map(np.asarray, (scores, labels, qualities))
    rows = []
    for coverage in np.linspace(.1, 1, 10):
        keep = qualities >= np.quantile(qualities, 1-coverage)
        prediction = scores[keep] >= threshold
        rows.append({"coverage": float(keep.mean()), "risk": float((prediction != labels[keep]).mean()), "quality_threshold": float(np.min(qualities[keep]))})
    return rows
