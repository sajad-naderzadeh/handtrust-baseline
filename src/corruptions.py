"""Controlled, synthetic image degradations; they are not real capture shifts."""
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

LEVELS = (1, 2, 3)
def corrupt(image, kind, level):
    if level not in LEVELS: raise ValueError("level must be 1, 2, or 3")
    if kind == "brightness": return ImageEnhance.Brightness(image).enhance((0.8, 0.6, 0.4)[level-1])
    if kind == "contrast": return ImageEnhance.Contrast(image).enhance((0.8, 0.6, 0.4)[level-1])
    if kind == "blur": return image.filter(ImageFilter.GaussianBlur((0.7, 1.4, 2.5)[level-1]))
    if kind == "rotate": return image.rotate((3, 7, 12)[level-1], fillcolor=0)
    if kind == "translate":
        pixels = (3, 7, 12)[level-1]; return image.transform(image.size, Image.AFFINE, (1, 0, pixels, 0, 1, pixels))
    if kind == "jpeg":
        buffer = BytesIO(); image.save(buffer, "JPEG", quality=(60, 35, 15)[level-1]); return Image.open(BytesIO(buffer.getvalue())).copy()
    if kind == "noise":
        arr = np.asarray(image).astype(np.float32); arr += np.random.normal(0, (5, 12, 24)[level-1], arr.shape)
        return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    raise ValueError(f"Unknown corruption: {kind}")
