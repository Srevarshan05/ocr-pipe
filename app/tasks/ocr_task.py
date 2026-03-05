# =============================================================================
# app/tasks/ocr_task.py
#
# Celery task: process_user_documents
#
# Full execution flow for one user:
#
#   1. Resolve all uploaded document files for the user
#   2. For each document:
#        a. If PDF  → pass path directly to PaddleOCRVL (native PDF support)
#           If JPG/PNG → preprocess image (EXIF, resize, RGB normalise)
#        b. Run PaddleOCRVL.predict() → get structured block list
#        c. Collect all text blocks into a flat string per document
#   3. Run per-document field extractors on the collected text
#   4. Merge all extracted fields into the master JSON schema
#   5. Write result JSON to /data/results/{user_id}/result.json
#   6. Return result dict (also stored in Celery/Redis result backend)
#
# Model lifecycle:
#   The PaddleOCRVL pipeline is loaded ONCE via get_ocr_pipeline() on the
#   first task execution. All subsequent tasks in the same worker process
#   reuse the cached instance. This is the correct pattern for the solo
#   Celery pool + single GPU configuration.
# =============================================================================

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from celery import Task
from celery.utils.log import get_task_logger
from celery.exceptions import SoftTimeLimitExceeded

from app.core.celery_app import celery_app
from app.core.config import settings
from app.ocr.engine import get_ocr_pipeline
from app.ocr.image_preprocessor import preprocess_image

logger = get_task_logger(__name__)

# ---------------------------------------------------------------------------
# Supported file extensions
# ---------------------------------------------------------------------------
PDF_EXT   = {".pdf"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Document type → filename stem mapping
# These stems must match what POST /upload-document saves files as.
# e.g. user uploads aadhaar → saved as "aadhaar.pdf" or "aadhaar.jpg"
# ---------------------------------------------------------------------------
DOCUMENT_TYPES = [
    "aadhaar",
    "pan",
    "tenth_marksheet",
    "hsc_marksheet",
    "transfer_cert",
    "community_cert",
    "abc_id",
    "srmjee",
]


# =============================================================================
# Base Task class
# =============================================================================

class OCRBaseTask(Task):
    abstract = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        user_id = args[0] if args else kwargs.get("user_id", "unknown")
        logger.error(
            f"[TASK FAILED] user_id={user_id} | task_id={task_id} | "
            f"error={type(exc).__name__}: {exc}"
        )

    def on_success(self, retval, task_id, args, kwargs):
        user_id = args[0] if args else kwargs.get("user_id", "unknown")
        status = retval.get("status", "?") if isinstance(retval, dict) else "?"
        logger.info(
            f"[TASK SUCCESS] user_id={user_id} | task_id={task_id} | "
            f"status={status}"
        )

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        user_id = args[0] if args else kwargs.get("user_id", "unknown")
        logger.warning(
            f"[TASK RETRY] user_id={user_id} | task_id={task_id} | "
            f"reason={exc}"
        )


# =============================================================================
# Main OCR Task
# =============================================================================

@celery_app.task(
    bind=True,
    base=OCRBaseTask,
    name="ocr_backend.process_user_documents",
    queue=settings.CELERY_QUEUE_NAME,
    max_retries=2,
    default_retry_delay=30,
)
def process_user_documents(self, user_id: str) -> dict:
    """
    Run the full OCR pipeline for all documents belonging to one user.

    Args:
        user_id: Student identifier. Must correspond to a directory at
                 {UPLOAD_DIR}/{user_id}/ containing the uploaded files.

    Returns:
        Structured result dict matching the master JSON schema.
        Also written to {RESULTS_DIR}/{user_id}/result.json.
    """
    logger.info(f"[START] user_id={user_id}")
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        # ==================================================================
        # PHASE 1 — Load the OCR pipeline (cached after first call)
        # ==================================================================
        logger.info(f"[{user_id}] Loading OCR pipeline ...")
        pipeline = get_ocr_pipeline()
        logger.info(f"[{user_id}] Pipeline ready")

        # ==================================================================
        # PHASE 2 — Discover uploaded documents for this user
        # ==================================================================
        user_upload_dir = Path(settings.UPLOAD_DIR) / user_id

        if not user_upload_dir.exists():
            logger.warning(f"[{user_id}] Upload directory not found: {user_upload_dir}")
            return _build_result(user_id, started_at, "failed",
                                 error="Upload directory not found")

        doc_files = _discover_documents(user_upload_dir)

        if not doc_files:
            logger.warning(f"[{user_id}] No supported documents found in {user_upload_dir}")
            return _build_result(user_id, started_at, "failed",
                                 error="No supported documents found")

        logger.info(f"[{user_id}] Found {len(doc_files)} document(s): {list(doc_files.keys())}")

        # ==================================================================
        # PHASE 3 — Per-document OCR inference
        # ==================================================================
        user_temp_dir = Path(settings.TEMP_DIR) / user_id
        user_temp_dir.mkdir(parents=True, exist_ok=True)

        raw_text_by_doc: Dict[str, str] = {}
        meta_by_doc: Dict[str, dict] = {}

        for doc_type, file_path in doc_files.items():
            logger.info(f"[{user_id}] Processing: {doc_type} ({Path(file_path).name})")

            text, confidence = _run_ocr_on_file(
                pipeline=pipeline,
                file_path=file_path,
                doc_type=doc_type,
                temp_dir=str(user_temp_dir),
                user_id=user_id,
            )

            raw_text_by_doc[doc_type] = text
            meta_by_doc[doc_type] = {
                "source_file": Path(file_path).name,
                "confidence": confidence,
            }

            logger.info(
                f"[{user_id}] {doc_type}: extracted {len(text)} chars "
                f"(confidence={confidence})"
            )

        # ==================================================================
        # PHASE 4 — Field extraction (regex + rule-based per document type)
        # ==================================================================
        logger.info(f"[{user_id}] Running field extractors ...")
        extracted = _extract_all_fields(raw_text_by_doc)

        # ==================================================================
        # PHASE 5 — Build final result and persist to disk
        # ==================================================================
        full_meta = _build_full_meta(meta_by_doc)

        result = {
            "user_id": user_id,
            "processed_at": started_at,
            "status": "completed",
            **extracted,
            "extraction_meta": full_meta,
        }

        _save_result(user_id, result)
        logger.info(f"[DONE] user_id={user_id} | status=completed")
        return result

    except SoftTimeLimitExceeded:
        logger.error(f"[TIMEOUT] Soft time limit exceeded for user_id={user_id}")
        return _build_result(user_id, started_at, "timeout",
                             error="Task exceeded soft time limit")

    except Exception as exc:
        logger.exception(f"[ERROR] user_id={user_id}: {exc}")
        raise self.retry(exc=exc)


# =============================================================================
# PHASE 3 helpers — file discovery and OCR inference
# =============================================================================

def _discover_documents(user_dir: Path) -> Dict[str, str]:
    """
    Scan the user upload directory and return {doc_type: absolute_file_path}
    for all recognised document types.
    """
    found: Dict[str, str] = {}
    for f in user_dir.iterdir():
        if not f.is_file():
            continue
        stem = f.stem.lower()
        ext  = f.suffix.lower()
        if stem in DOCUMENT_TYPES and ext in (PDF_EXT | IMAGE_EXT):
            found[stem] = str(f)
    return found


def _run_ocr_on_file(
    pipeline,
    file_path: str,
    doc_type: str,
    temp_dir: str,
    user_id: str,
) -> tuple:
    """
    Run PaddleOCRVL inference on one document file.

    Returns:
        (full_text: str, confidence: str | None)

    Routing logic:
      PDF  → passed directly to pipeline.predict() — PaddleOCRVL handles
             page splitting internally.
      Image → preprocessed (EXIF correction, RGB conversion, resize) then
              passed to pipeline.predict().

    Result parsing:
      pipeline.predict() returns a generator. Each item corresponds to one
      page (PDFs) or the single image. Each item's .json property contains:
        parsing_res_list: list of blocks, each with:
          block_label:   "text" | "table" | "formula" | "image" | "seal" | ...
          block_content: the OCR'd text content of that block

    We concatenate all non-empty, non-visual block_content values in order.
    """
    path = Path(file_path)
    ext  = path.suffix.lower()

    try:
        # ------------------------------------------------------------------
        # Prepare inference input
        # ------------------------------------------------------------------
        if ext in PDF_EXT:
            infer_input = file_path          # PDF: pass directly
        else:
            infer_input = preprocess_image(  # Image: normalise first
                file_path, output_dir=temp_dir
            )

        # ------------------------------------------------------------------
        # Run inference — consume generator across all pages
        # ------------------------------------------------------------------
        all_blocks: List[str] = []
        block_count = 0
        page_count  = 0

        for page_result in pipeline.predict(infer_input):
            page_count += 1
            page_json  = page_result.json   # dict, documented by PaddleOCR

            parsing_blocks = page_json.get("parsing_res_list", [])

            for block in parsing_blocks:
                label   = block.get("block_label", "")
                content = block.get("block_content", "").strip()

                if not content:
                    continue
                # Skip purely visual elements (no text to extract)
                if label in {"image", "figure", "chart"}:
                    continue

                all_blocks.append(content)
                block_count += 1

        text = "\n".join(all_blocks)

        # Confidence based on block density
        if block_count == 0:
            confidence = "low"
        elif block_count >= 5:
            confidence = "high"
        else:
            confidence = "medium"

        logger.debug(
            f"  [{doc_type}] pages={page_count} blocks={block_count} "
            f"chars={len(text)} conf={confidence}"
        )
        return text, confidence

    except Exception as exc:
        logger.error(
            f"OCR inference failed for {doc_type} ({path.name}): {exc}"
        )
        return "", None


# =============================================================================
# PHASE 4 — Field extraction dispatch
# =============================================================================

def _extract_all_fields(raw_text_by_doc: Dict[str, str]) -> dict:
    """
    Dispatch field extractors and merge into the master schema sections.
    Extractors are imported here (not at module top) because this module is
    also imported by the API container, which does not have the extraction
    subpackage available yet during the current build step.
    """
    from app.extraction.aadhaar        import AadhaarExtractor
    from app.extraction.pan            import PanExtractor
    from app.extraction.marksheet      import MarksheetExtractor
    from app.extraction.transfer_cert  import TransferCertExtractor
    from app.extraction.community_cert import CommunityCertExtractor
    from app.extraction.abc_id         import AbcIdExtractor
    from app.extraction.srmjee         import SrmjeeExtractor

    aadhaar_data = AadhaarExtractor(raw_text_by_doc.get("aadhaar", "")).extract()
    pan_data     = PanExtractor(raw_text_by_doc.get("pan", "")).extract()
    tc_data      = TransferCertExtractor(raw_text_by_doc.get("transfer_cert", "")).extract()

    personal_details = {
        "student_name":          _coalesce(aadhaar_data.get("student_name"),     tc_data.get("student_name")),
        "father_name":           _coalesce(aadhaar_data.get("father_name"),      tc_data.get("father_name")),
        "mother_name":           tc_data.get("mother_name"),
        "gender":                _coalesce(aadhaar_data.get("gender"),           tc_data.get("gender")),
        "date_of_birth":         _coalesce(aadhaar_data.get("date_of_birth"),    tc_data.get("date_of_birth")),
        "aadhaar_number":        aadhaar_data.get("aadhaar_number"),
        "nationality":           _coalesce(tc_data.get("nationality"),           aadhaar_data.get("nationality")),
        "permanent_address":     aadhaar_data.get("permanent_address"),
        "parent_contact_number": tc_data.get("parent_contact_number"),
        "parent_email_id":       tc_data.get("parent_email_id"),
        "father_occupation":     tc_data.get("father_occupation"),
        "mother_occupation":     tc_data.get("mother_occupation"),
        "father_organization":   tc_data.get("father_organization"),
        "mother_organization":   tc_data.get("mother_organization"),
        "father_annual_income":  tc_data.get("father_annual_income"),
        "mother_annual_income":  tc_data.get("mother_annual_income"),
    }

    tenth_data = MarksheetExtractor(
        raw_text_by_doc.get("tenth_marksheet", ""), expected_level="tenth"
    ).extract()

    hsc_data = MarksheetExtractor(
        raw_text_by_doc.get("hsc_marksheet", ""), expected_level="hsc"
    ).extract()

    tenth_marksheet = {k: tenth_data.get(k) for k in [
        "institution_name", "board", "register_number",
        "year_of_passing", "total_marks", "max_marks", "percentage"
    ]}

    hsc_marksheet = {k: hsc_data.get(k) for k in [
        "institution_name", "board", "register_number",
        "year_of_passing", "total_marks", "max_marks", "percentage"
    ]}

    comm_data   = CommunityCertExtractor(raw_text_by_doc.get("community_cert", "")).extract()
    abc_data    = AbcIdExtractor(raw_text_by_doc.get("abc_id", "")).extract()
    srmjee_data = SrmjeeExtractor(raw_text_by_doc.get("srmjee", "")).extract()

    certificates = {
        "community":                    _coalesce(comm_data.get("community"),  tc_data.get("community")),
        "caste":                        _coalesce(comm_data.get("caste"),      tc_data.get("caste")),
        "community_certificate_number": comm_data.get("community_certificate_number"),
        "abc_id":                       abc_data.get("abc_id"),
        "srmjee_rank":                  srmjee_data.get("srmjee_rank"),
        "srmjee_score":                 srmjee_data.get("srmjee_score"),
    }

    return {
        "personal_details": personal_details,
        "tenth_marksheet":  tenth_marksheet,
        "hsc_marksheet":    hsc_marksheet,
        "certificates":     certificates,
    }


# =============================================================================
# PHASE 5 helpers
# =============================================================================

def _build_full_meta(meta_by_doc: Dict[str, dict]) -> dict:
    null_entry = {"source_file": None, "confidence": None}
    return {
        doc_type: meta_by_doc.get(doc_type, null_entry)
        for doc_type in [
            "aadhaar", "pan", "tenth_marksheet", "hsc_marksheet",
            "transfer_cert", "community_cert", "abc_id", "srmjee",
        ]
    }


def _build_result(user_id, started_at, status, error=None):
    null_marks = {k: None for k in [
        "institution_name", "board", "register_number",
        "year_of_passing", "total_marks", "max_marks", "percentage"
    ]}
    result = {
        "user_id": user_id,
        "processed_at": started_at,
        "status": status,
        "personal_details": {k: None for k in [
            "student_name", "father_name", "mother_name", "gender",
            "date_of_birth", "aadhaar_number", "nationality", "permanent_address",
            "parent_contact_number", "parent_email_id", "father_occupation",
            "mother_occupation", "father_organization", "mother_organization",
            "father_annual_income", "mother_annual_income",
        ]},
        "tenth_marksheet": null_marks.copy(),
        "hsc_marksheet":   null_marks.copy(),
        "certificates": {k: None for k in [
            "community", "caste", "community_certificate_number",
            "abc_id", "srmjee_rank", "srmjee_score",
        ]},
        "extraction_meta": {
            doc: {"source_file": None, "confidence": None}
            for doc in ["aadhaar", "pan", "tenth_marksheet", "hsc_marksheet",
                        "transfer_cert", "community_cert", "abc_id", "srmjee"]
        },
    }
    if error:
        result["error"] = error
    return result


def _save_result(user_id: str, result: dict) -> None:
    out_dir  = Path(settings.RESULTS_DIR) / user_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "result.json"
    with open(str(out_file), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"Result saved → {out_file}")


def _coalesce(*values):
    for v in values:
        if v is not None:
            return v
    return None
