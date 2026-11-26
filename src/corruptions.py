"""Controlled, synthetic image degradations; they are not real capture shifts."""
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

LEVELS = (1, 2, 3)

# Definitions are deliberately explicit so results can be reproduced and reported.
SEVERITY_DEFINITIONS = {
    "brightness": (0.8, 0.6, 0.4), "contrast": (0.8, 0.6, 0.4),
    "blur": (0.7, 1.4, 2.5), "noise": (5, 12, 24), "jpeg": (60, 35, 15),
    "rotate": (3, 7, 12), "translate": (3, 7, 12),
}


def corrupt(image, kind, level, rng=None):
    """Apply a deterministic corruption when an RNG is supplied.

    `rng` is used only for noise. Evaluation supplies a stable per-image RNG,
    preventing repeated runs from sampling different noise fields.
    """
    if level not in LEVELS: raise ValueError("level must be 1, 2, or 3")
    if kind == "brightness": return ImageEnhance.Brightness(image).enhance(SEVERITY_DEFINITIONS[kind][level-1])
    if kind == "contrast": return ImageEnhance.Contrast(image).enhance(SEVERITY_DEFINITIONS[kind][level-1])
    if kind == "blur": return image.filter(ImageFilter.GaussianBlur(SEVERITY_DEFINITIONS[kind][level-1]))
    if kind == "rotate": return image.rotate(SEVERITY_DEFINITIONS[kind][level-1], fillcolor=0)
    if kind == "translate":
        pixels = SEVERITY_DEFINITIONS[kind][level-1]; return image.transform(image.size, Image.AFFINE, (1, 0, pixels, 0, 1, pixels))
    if kind == "jpeg":
        buffer = BytesIO(); image.save(buffer, "JPEG", quality=SEVERITY_DEFINITIONS[kind][level-1]); return Image.open(BytesIO(buffer.getvalue())).copy()
    if kind == "noise":
        rng = rng or np.random.default_rng()
        arr = np.asarray(image).astype(np.float32); arr += rng.normal(0, SEVERITY_DEFINITIONS[kind][level-1], arr.shape)
        return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    raise ValueError(f"Unknown corruption: {kind}")
