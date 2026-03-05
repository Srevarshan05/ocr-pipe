# =============================================================================
# app/ocr/pdf_processor.py
#
# PDF → image conversion using pdf2image (poppler backend).
#
# Why we need this even though PaddleOCRVL accepts PDFs natively:
#   PaddleOCRVL can directly process PDF paths and handles page splitting
#   internally. However, we still need this module for two reasons:
#
#   1. Pre-validation: Detect corrupted or password-protected PDFs early,
#      before they reach the OCR pipeline and cause cryptic errors.
#
#   2. Image-level preprocessing: Some uploaded PDFs are scans at very low
#      DPI (72–96 DPI). Converting to images at 300 DPI before passing to
#      PaddleOCRVL significantly improves OCR accuracy on such documents.
#
#   3. Fallback path: If PaddleOCRVL's internal PDF renderer fails, we can
#      fall back to pdf2image-converted paths.
#
# For well-formed PDFs we pass the PDF path directly to PaddleOCRVL
# (faster, lower memory). For problematic PDFs we convert first.
# =============================================================================

import os
from pathlib import Path
from typing import List

from loguru import logger

from app.core.config import settings


def pdf_to_images(pdf_path: str, output_dir: str) -> List[str]:
    """
    Convert a PDF file to a list of PNG image file paths.

    Each page of the PDF becomes one PNG file:
        {output_dir}/{stem}_page_{N:04d}.png
    where N is 1-indexed.

    Args:
        pdf_path:   Absolute path to the input PDF file.
        output_dir: Directory where output images are written.
                    Created if it does not exist.

    Returns:
        Sorted list of absolute paths to the generated PNG files.
        Empty list if conversion fails (error is logged, not raised).
    """
    from pdf2image import convert_from_path
    from pdf2image.exceptions import (
        PDFInfoNotInstalledError,
        PDFPageCountError,
        PDFSyntaxError,
    )

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = pdf_path.stem
    image_paths: List[str] = []

    logger.debug(f"Converting PDF to images: {pdf_path.name}")

    try:
        pages = convert_from_path(
            str(pdf_path),
            dpi=settings.PDF_DPI,           # 300 DPI — good balance of quality vs speed
            fmt=settings.PDF_IMAGE_FORMAT,  # "PNG"
            thread_count=2,                 # Use 2 threads for page rendering
            use_pdftocairo=True,            # pdftocairo is faster than pdftoppm
        )
    except PDFInfoNotInstalledError:
        logger.error(
            "poppler-utils is not installed or not in PATH. "
            "Install with: apt-get install -y poppler-utils"
        )
        return []
    except PDFPageCountError:
        logger.error(f"Cannot read page count from PDF: {pdf_path.name}. "
                     "File may be corrupted or password-protected.")
        return []
    except PDFSyntaxError as exc:
        logger.error(f"PDF syntax error in {pdf_path.name}: {exc}")
        return []
    except Exception as exc:
        logger.error(f"Unexpected error converting {pdf_path.name}: {exc}")
        return []

    for page_num, page_image in enumerate(pages, start=1):
        out_filename = f"{stem}_page_{page_num:04d}.png"
        out_path = output_dir / out_filename
        page_image.save(str(out_path), "PNG")
        image_paths.append(str(out_path))
        logger.debug(f"  Saved page {page_num}/{len(pages)} → {out_filename}")

    logger.info(
        f"PDF converted: {pdf_path.name} "
        f"({len(image_paths)} pages @ {settings.PDF_DPI} DPI)"
    )
    return sorted(image_paths)


def validate_pdf(pdf_path: str) -> bool:
    """
    Quickly validate that a PDF file is readable and non-empty.

    Uses pdfinfo (poppler) to check without loading pages.

    Returns:
        True if the PDF is valid, False otherwise.
    """
    try:
        from pdf2image import pdfinfo_from_path
        info = pdfinfo_from_path(str(pdf_path))
        page_count = info.get("Pages", 0)
        if page_count == 0:
            logger.warning(f"PDF has 0 pages: {pdf_path}")
            return False
        return True
    except Exception as exc:
        logger.warning(f"PDF validation failed for {pdf_path}: {exc}")
        return False


def get_pdf_page_count(pdf_path: str) -> int:
    """
    Return the number of pages in a PDF without converting them.
    Returns 0 if the count cannot be determined.
    """
    try:
        from pdf2image import pdfinfo_from_path
        info = pdfinfo_from_path(str(pdf_path))
        return int(info.get("Pages", 0))
    except Exception:
        return 0
