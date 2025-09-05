from app.utils.image_utils import (
    load_image_from_bytes,
    convert_to_grayscale,
    enhance_contrast,
    apply_adaptive_threshold,
    denoise_image,
    resize_image_if_small
)

def preprocess_image_for_black_text(image_bytes: bytes):
    # Cargar imagen desde bytes
    img = load_image_from_bytes(image_bytes)

    # Convertir a escala de grises
    gray = convert_to_grayscale(img)

    # Mejorar contraste
    contrast = enhance_contrast(gray)

    # Binarización adaptativa
    binary = apply_adaptive_threshold(contrast)

    # Eliminación de ruido
    denoised = denoise_image(binary, h=30)

    # Redimensionar si es muy pequeña
    final_img = resize_image_if_small(denoised, min_size=(300, 300))

    return final_img
