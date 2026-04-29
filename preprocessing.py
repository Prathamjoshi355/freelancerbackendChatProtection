from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2

from exceptions import ImagePreprocessingError, InvalidImagePathError


ImagePath = Union[str, Path]


def validate_image_path(image_path: ImagePath) -> Path:
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise InvalidImagePathError(f"Image path does not exist or is not a file: {path}")
    return path


def preprocess_image(
    image_path: ImagePath,
    *,
    resize_scale: float = 2.0,
    gaussian_kernel_size: tuple[int, int] = (5, 5),
):
    """
    Preprocess an image before OCR.

    Steps:
    1. Convert to grayscale
    2. Apply Gaussian blur
    3. Apply binary thresholding with Otsu's method
    4. Resize for improved OCR accuracy
    """

    path = validate_image_path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise ImagePreprocessingError(f"Unable to read image data from: {path}")

    try:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(grayscale, gaussian_kernel_size, 0)
        _, thresholded = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        processed = cv2.resize(
            thresholded,
            None,
            fx=resize_scale,
            fy=resize_scale,
            interpolation=cv2.INTER_CUBIC,
        )
    except cv2.error as exc:
        raise ImagePreprocessingError(f"OpenCV preprocessing failed: {exc}") from exc

    return processed
