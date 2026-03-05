# =============================================================================
# app/extraction/pan.py
# Fields: pan_number, student_name, date_of_birth, father_name
# Note: PAN is a secondary document — used for cross-validation only.
#       Fields extracted here are not part of the master schema output
#       but are useful for verifying Aadhaar data.
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class PanExtractor(BaseExtractor):
    """
    Extracts fields from PAN card OCR text.

    PAN card layout (Income Tax Dept of India):
      - PAN number: 10-character alphanumeric (ABCDE1234F format)
      - Name of card holder
      - Father's name
      - Date of birth
    """

    # ABCDE1234F — 5 alpha, 4 numeric, 1 alpha
    _PAN_PATTERN = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")

    def extract(self) -> dict:
        result = {
            "pan_number":    None,
            "student_name":  None,
            "date_of_birth": None,
            "father_name":   None,
        }

        if not self.text:
            return result

        try:
            result["pan_number"]    = self._extract_pan()
            result["student_name"]  = self._extract_name()
            result["father_name"]   = self._extract_father()
            result["date_of_birth"] = self._extract_dob()
        except Exception as exc:
            logger.error(f"[PanExtractor] Error: {exc}")

        return result

    def _extract_pan(self) -> Optional[str]:
        m = self._PAN_PATTERN.search(self.norm)
        return m.group(1).upper() if m else None

    def _extract_name(self) -> Optional[str]:
        # PAN cards label the holder's name explicitly
        name = self._find_label("Name", "Card Holder Name")
        if name:
            return self._clean_name(name)

        # Fallback: find the line before "Father's Name"
        lines = [l.strip() for l in self.text.split("\n") if l.strip()]
        for i, line in enumerate(lines):
            if re.search(r"father", line, re.IGNORECASE) and i > 0:
                candidate = lines[i - 1]
                if re.match(r"^[A-Za-z\s]+$", candidate) and len(candidate.split()) >= 2:
                    return self._clean_name(candidate)
        return None

    def _extract_father(self) -> Optional[str]:
        raw = self._find_label("Father's Name", "Fathers Name", "Father Name")
        return self._clean_name(raw)

    def _extract_dob(self) -> Optional[str]:
        raw = self._find(
            r"(?:Date\s*of\s*Birth|DOB)\s*[:\-]?\s*(\d{2}[/\-.]\d{2}[/\-.]\d{4})"
        )
        if raw:
            return re.sub(r"[-.]", "/", raw)
        return self._extract_date()
