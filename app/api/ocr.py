from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from app.services.ocr_service import process_image_for_ocr

router = APIRouter()

@router.post("/")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        text = process_image_for_ocr(contents)
        return JSONResponse(content={"text": text})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
