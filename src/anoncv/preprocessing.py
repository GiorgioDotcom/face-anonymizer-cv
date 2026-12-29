"""Image preparation before detection. No geometric change: boxes map 1:1 to the original image.

Course references: dispensa cap. 1-2 (colour, histogram, CLAHE, filters), cap. 11 (augmentation).
"""

import io
from pathlib import Path

import cv2
import numpy as np


def load_image(path) -> np.ndarray:
    """Read an image file as BGR uint8 (OpenCV convention). Raises if it is missing or unreadable."""
    return decode_image(Path(path).read_bytes())


def decode_image(data: bytes) -> np.ndarray:
    """Decode the bytes of an image file to BGR uint8, upright. Raises ValueError if unreadable.

    OpenCV reads JPEG and PNG. HEIC, the default format of iPhone photos, goes through pillow-heif.
    """
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is not None:
        return img
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener

    register_heif_opener()
    try:
        rgb = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except OSError as e:  # PIL's "cannot identify image file" is an OSError
        raise ValueError("not a readable image") from e
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Local contrast equalisation on the L channel (LAB).

    Faces in shadow or backlight have low local contrast and get missed; CLAHE lifts them
    without shifting skin colours (only lightness is touched) and the clip limit stops it
    from amplifying noise in flat areas.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Edge-preserving smoothing: bilateral removes sensor noise but keeps the face contours HOG needs."""
    if method == "bilateral":
        return cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (5, 5), 0)
    return img


def preprocess(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Default chain before every detector: denoise -> CLAHE."""
    p = cfg["preprocessing"]
    img = denoise(img, p.get("denoise", "none"))
    return apply_clahe(img, p["clahe"]["clip_limit"], p["clahe"]["tile_grid"])
