# =============================================================================
# app/ocr/image_preprocessor.py
#
# Image preprocessing before OCR inference.
#
# PaddleOCRVL handles most preprocessing internally (orientation correction,
# unwarping if enabled, dynamic resolution scaling). However, raw uploads can
# arrive in states that hurt inference quality before PaddleOCR even sees them:
#
#   - Very small images (< 800px) → upscale to improve text legibility
#   - Very large images (> MAX_IMAGE_SIZE) → downscale to save VRAM
#   - EXIF rotation not applied → image appears rotated to the model
#   - Greyscale mode (mode "L") → some VL models prefer RGB
#   - RGBA / CMYK (from scanned PDFs) → convert to RGB
#
# This module applies these normalizations and writes the result to the
# temp directory. The OCR engine then receives clean, consistently-sized
# RGB images.
# =============================================================================

import os
from pathlib import Path
from typing import Optional

from loguru import logger
from PIL import Image, ImageOps, ExifTags

from app.core.config import settings


# Minimum dimension — images smaller than this are upscaled
MIN_DIMENSION_PX = 800

# Maximum dimension — images larger than this are downscaled (saves VRAM)
MAX_DIMENSION_PX = settings.OCR_MAX_IMAGE_SIZE  # default: 1920


def preprocess_image(image_path: str, output_dir: Optional[str] = None) -> str:
    """
    Preprocess a JPG/PNG image for OCR inference.

    Steps applied:
      1. Load image via Pillow
      2. Apply EXIF orientation (fixes rotated phone photos)
      3. Convert to RGB (handles RGBA, CMYK, greyscale modes)
      4. Resize if too small or too large
      5. Save to output_dir (or in-place if output_dir is None)

    Args:
        image_path: Path to the source image (JPG or PNG).
        output_dir: Directory to write the preprocessed image.
                    If None, the preprocessed image overwrites the source.

    Returns:
        Absolute path to the preprocessed image.
    """
    image_path = Path(image_path)

    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        dest_path = Path(output_dir) / f"pre_{image_path.name}"
    else:
        dest_path = image_path  # in-place

    logger.debug(f"Preprocessing image: {image_path.name}")

    try:
        img = Image.open(str(image_path))

        # ----------------------------------------------------------------
        # Step 1: Apply EXIF orientation
        # Phone cameras embed rotation metadata instead of rotating pixels.
        # Without this, a portrait photo looks landscape to the OCR model.
        # ImageOps.exif_transpose() applies the rotation and strips the tag.
        # ----------------------------------------------------------------
        img = ImageOps.exif_transpose(img)

        # ----------------------------------------------------------------
        # Step 2: Convert to RGB
        # PaddleOCRVL expects 3-channel RGB.
        # Common problem modes:
        #   "RGBA" → PNG with transparency (alpha channel)
        #   "CMYK" → some scanner outputs
        #   "L"    → greyscale scan
        #   "P"    → palette-mode PNG
        # All are safe to convert to RGB for OCR purposes.
        # ----------------------------------------------------------------
        if img.mode != "RGB":
            logger.debug(f"  Converting mode {img.mode} → RGB")
            img = img.convert("RGB")

        # ----------------------------------------------------------------
        # Step 3: Resize
        # ----------------------------------------------------------------
        w, h = img.size
        needs_resize, new_w, new_h = _compute_resize(w, h)

        if needs_resize:
            logger.debug(
                f"  Resizing {w}×{h} → {new_w}×{new_h}"
            )
            img = img.resize((new_w, new_h), Image.LANCZOS)

        # ----------------------------------------------------------------
        # Step 4: Save
        # Always save as PNG to avoid JPEG re-compression artifacts.
        # PNG is lossless and PaddleOCRVL handles it natively.
        # ----------------------------------------------------------------
        save_path = dest_path.with_suffix(".png")
        img.save(str(save_path), "PNG")
        logger.debug(f"  Saved preprocessed image → {save_path.name}")

        return str(save_path)

    except Exception as exc:
        logger.warning(
            f"Image preprocessing failed for {image_path.name}: {exc}. "
            "Using original file."
        )
        # Fall back to original — OCR may still succeed
        return str(image_path)


def preprocess_image_list(image_paths: list, output_dir: str) -> list:
    """
    Preprocess a list of images, returning a list of preprocessed paths
    in the same order.

    Args:
        image_paths:  List of source image paths.
        output_dir:   Directory for preprocessed outputs.

    Returns:
        List of preprocessed image paths.
    """
    preprocessed = []
    for path in image_paths:
        out = preprocess_image(path, output_dir=output_dir)
        preprocessed.append(out)
    return preprocessed


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_resize(w: int, h: int) -> tuple:
    """
    Determine whether an image needs resizing and compute new dimensions.

    Rules:
      - If the longest side exceeds MAX_DIMENSION_PX → downscale (VRAM safety)
      - If the shortest side is below MIN_DIMENSION_PX → upscale (OCR quality)
      - Otherwise → no resize

    Aspect ratio is always preserved.

    Returns:
        (needs_resize: bool, new_w: int, new_h: int)
    """
    max_side = max(w, h)
    min_side = min(w, h)

    if max_side > MAX_DIMENSION_PX:
        scale = MAX_DIMENSION_PX / max_side
        return True, int(w * scale), int(h * scale)

    if min_side < MIN_DIMENSION_PX:
        scale = MIN_DIMENSION_PX / min_side
        # Cap scale so we don't accidentally exceed MAX_DIMENSION_PX
        scale = min(scale, MAX_DIMENSION_PX / max_side)
        return True, int(w * scale), int(h * scale)

    return False, w, h
