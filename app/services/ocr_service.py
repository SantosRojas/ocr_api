from app.services.image_preprocessing import preprocess_image_for_black_text
from app.adapters.easyocr_adapter import apply_easyocr

def process_image_for_ocr(image_bytes: bytes):
    processed_img = preprocess_image_for_black_text(image_bytes)
    return apply_easyocr(processed_img)
