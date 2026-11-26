import numpy as np
from PIL import Image

from src.corruptions import corrupt
from src.reliability import laplacian_variance


def test_blur_severity_reduces_high_frequency_content():
    checkerboard = ((np.indices((96, 96)).sum(axis=0) % 2) * 255).astype(np.uint8)
    image = Image.fromarray(checkerboard).convert("RGB")
    qualities = [laplacian_variance(corrupt(image, "blur", level)) for level in (1, 2, 3)]
    assert qualities[0] > qualities[1] > qualities[2]
