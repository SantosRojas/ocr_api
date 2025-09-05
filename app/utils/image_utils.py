import cv2
import numpy as np
from typing import Tuple

def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Convierte bytes de imagen a un array de OpenCV."""
    npimg = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(npimg, cv2.IMREAD_COLOR)

def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen a escala de grises."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Aplica mejora de contraste usando CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)

def apply_adaptive_threshold(image: np.ndarray) -> np.ndarray:
    """Aplica binarización adaptativa."""
    return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 15, 10)

def denoise_image(image: np.ndarray, h: int = 30) -> np.ndarray:
    """Aplica eliminación de ruido."""
    return cv2.fastNlMeansDenoising(image, h=h)

def resize_image_if_small(image: np.ndarray, min_size: Tuple[int, int] = (300, 300)) -> np.ndarray:
    """Redimensiona la imagen si es más pequeña que el tamaño mínimo."""
    height, width = image.shape[:2]
    if height < min_size[1] or width < min_size[0]:
        return cv2.resize(image, (width * 2, height * 2), interpolation=cv2.INTER_LINEAR)
    return image

def save_image_debug(image: np.ndarray, path: str) -> None:
    """Guarda una imagen en disco para depuración."""
    cv2.imwrite(path, image)
