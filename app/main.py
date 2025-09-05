from fastapi import FastAPI
from app.api.ocr import router as ocr_router

app = FastAPI(title="OCR API with EasyOCR")

app.include_router(ocr_router, prefix="/ocr", tags=["OCR"])
