class OCRModuleError(Exception):
    """Base error for OCR module failures."""


class InvalidImagePathError(OCRModuleError):
    """Raised when the provided image path does not exist or is not a file."""


class ImagePreprocessingError(OCRModuleError):
    """Raised when OpenCV cannot load or preprocess the image."""


class OCRExtractionError(OCRModuleError):
    """Raised when Tesseract OCR cannot extract text."""
