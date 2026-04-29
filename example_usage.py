from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from FreelancerChatProtection import (
    OCRConfig,
    OCRModuleError,
    RuleBasedTextEnhancer,
    extract_text_from_image,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OCR against a user-uploaded image.")
    parser.add_argument("image_path", help="Path to the image file to scan.")
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Enable rule-based post-OCR enhancement for fraud detection normalization.",
    )
    parser.add_argument(
        "--tesseract-cmd",
        help="Optional absolute path to the Tesseract executable if it is not on PATH.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_path = Path(args.image_path)

    config = OCRConfig(
        enable_enhancement=args.enhance,
        enhancer=RuleBasedTextEnhancer(),
        tesseract_cmd=args.tesseract_cmd,
    )

    try:
        extracted_text = extract_text_from_image(
            image_path,
            enable_enhancement=args.enhance,
            config=config,
        )
    except OCRModuleError as exc:
        print(f"OCR failed: {exc}")
        return 1

    print(f"Image: {image_path}")
    print(f"AI enhancement enabled: {args.enhance}")
    print("Extracted text:")
    print("-" * 40)
    print(extracted_text or "[no text detected]")
    print("-" * 40)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
