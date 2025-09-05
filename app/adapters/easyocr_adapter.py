import easyocr
import cv2

reader = easyocr.Reader(['es', 'en'])

def apply_easyocr(image_array):
    _, img_encoded = cv2.imencode('.jpg', image_array)
    img_bytes = img_encoded.tobytes()
    results = reader.readtext(img_bytes, detail=0)
    return results
