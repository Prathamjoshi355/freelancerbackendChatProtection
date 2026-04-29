from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import pytesseract

from exceptions import ImagePreprocessingError, OCRExtractionError
from preprocessing import ImagePath, preprocess_image
from text_cleaner import RuleBasedTextEnhancer, TextEnhancer


@dataclass(slots=True)
class OCRConfig:
    resize_scale: float = 2.0
    gaussian_kernel_size: tuple[int, int] = (5, 5)
    tesseract_config: str = "--oem 3 --psm 6"
    enable_enhancement: bool = False
    enhancer: Optional[Union[TextEnhancer, Callable[[str], str]]] = None
    tesseract_cmd: Optional[str] = None


@dataclass(slots=True)
class OCRResult:
    extracted_text: str
    processed_text: str


def configure_tesseract(config: OCRConfig) -> None:
    if config.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd


def clean_ocr_output(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def apply_text_enhancement(
    text: str,
    enhancer: Optional[Union[TextEnhancer, Callable[[str], str]]],
) -> str:
    if enhancer is None:
        enhancer = RuleBasedTextEnhancer()

    if hasattr(enhancer, "enhance"):
        return enhancer.enhance(text)  # type: ignore[union-attr]
    return enhancer(text)  # type: ignore[misc]


def analyze_image(
    image_path: ImagePath,
    *,
    enable_enhancement: bool = False,
    enhancer: Optional[Union[TextEnhancer, Callable[[str], str]]] = None,
    config: Optional[OCRConfig] = None,
) -> OCRResult:
    runtime_config = config or OCRConfig()
    configure_tesseract(runtime_config)

    try:
        processed_image = preprocess_image(
            image_path,
            resize_scale=runtime_config.resize_scale,
            gaussian_kernel_size=runtime_config.gaussian_kernel_size,
        )
    except ImagePreprocessingError:
        raise
    except Exception as exc:
        raise ImagePreprocessingError(f"Unexpected preprocessing failure: {exc}") from exc

    try:
        raw_text = pytesseract.image_to_string(
            processed_image,
            config=runtime_config.tesseract_config,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRExtractionError(
            "Tesseract OCR binary was not found. Install Tesseract and add it to PATH, "
            "or provide OCRConfig(tesseract_cmd='...')."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise OCRExtractionError(f"Tesseract OCR failed: {exc}") from exc
    except Exception as exc:
        raise OCRExtractionError(f"Unexpected OCR failure: {exc}") from exc

    extracted_text = clean_ocr_output(raw_text)
    processed_text = extracted_text

    should_enhance = enable_enhancement or runtime_config.enable_enhancement
    if processed_text and should_enhance:
        processed_text = apply_text_enhancement(
            processed_text,
            enhancer or runtime_config.enhancer,
        )

    return OCRResult(
        extracted_text=extracted_text,
        processed_text=processed_text,
    )


def extract_text_from_image(
    image_path: ImagePath,
    *,
    enable_enhancement: bool = False,
    enhancer: Optional[Union[TextEnhancer, Callable[[str], str]]] = None,
    config: Optional[OCRConfig] = None,
) -> str:
    result = analyze_image(
        image_path,
        enable_enhancement=enable_enhancement,
        enhancer=enhancer,
        config=config,
    )
    return result.processed_text if (enable_enhancement or (config and config.enable_enhancement)) else result.extracted_text


def analyze_image_bytes(
    image_bytes: bytes,
    *,
    suffix: str = ".png",
    enable_enhancement: bool = False,
    enhancer: Optional[Union[TextEnhancer, Callable[[str], str]]] = None,
    config: Optional[OCRConfig] = None,
) -> OCRResult:
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".png")
    try:
        temp_file.write(image_bytes)
        temp_file.flush()
        return analyze_image(
            Path(temp_file.name),
            enable_enhancement=enable_enhancement,
            enhancer=enhancer,
            config=config,
        )
    finally:
        temp_file.close()
        try:
            os.unlink(temp_file.name)
        except OSError:
            pass
