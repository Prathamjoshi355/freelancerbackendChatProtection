from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from exceptions import ImagePreprocessingError, InvalidImagePathError, OCRExtractionError
from image_ocr import OCRConfig, analyze_image_bytes
from text_cleaner import RuleBasedTextEnhancer, normalize_text


app = FastAPI(
    title="FreelancerChatProtection OCR Service",
    version="1.0.0",
    description="Standalone OCR + text processing API for chat fraud-detection pipelines.",
)


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1)


class AnalyzeTextResponse(BaseModel):
    input_text: str
    processed_text: str


class AnalyzeImageResponse(BaseModel):
    extracted_text: str
    processed_text: str


@app.get("/")
async def root():
    return {
        "service": "FreelancerChatProtection",
        "status": "ok",
        "health": "/health",
        "docs": "/docs",
        "analyze_image": "/analyze-image",
        "analyze_text": "/analyze-text",
    }


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "FreelancerChatProtection"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _ensure_supported_image(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "upload.bin").suffix.lower()
    content_type = str(upload.content_type or "").lower()
    if not content_type.startswith("image/") and suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only image uploads are supported on /analyze-image.",
        )
    return suffix or ".png"


@app.post("/analyze-image", response_model=AnalyzeImageResponse)
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    enable_enhancement: bool = Form(True),
    tesseract_cmd: str | None = Form(None),
):
    suffix = _ensure_supported_image(file)
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    config = OCRConfig(
        enable_enhancement=enable_enhancement,
        enhancer=RuleBasedTextEnhancer(),
        tesseract_cmd=tesseract_cmd,
    )

    try:
        result = await run_in_threadpool(
            analyze_image_bytes,
            image_bytes,
            suffix=suffix,
            enable_enhancement=enable_enhancement,
            config=config,
        )
    except InvalidImagePathError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ImagePreprocessingError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except OCRExtractionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return AnalyzeImageResponse(
        extracted_text=result.extracted_text,
        processed_text=result.processed_text,
    )


@app.post("/analyze-text", response_model=AnalyzeTextResponse)
async def analyze_text_endpoint(payload: AnalyzeTextRequest):
    processed_text = await run_in_threadpool(normalize_text, payload.text)
    return AnalyzeTextResponse(
        input_text=payload.text,
        processed_text=processed_text,
    )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.2", port=8004)


if __name__ == "__main__":
    main()
