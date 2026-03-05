# =============================================================================
# app/extraction/abc_id.py
# Fields: abc_id
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class AbcIdExtractor(BaseExtractor):
    """
    Extracts the ABC (Academic Bank of Credits) ID from the ABC ID card.

    The ABC ID is a 12-digit number issued by the Government of India's
    Academic Bank of Credits portal (abc.gov.in).

    Layout:
      - Header: "Academic Bank of Credits" or "ABC"
      - ID number: 12 digits, may be labelled "ABC ID:" or unlabelled
      - Student name, institution, year (not extracted — cross-validation only)
    """

    def extract(self) -> dict:
        result = {"abc_id": None}

        if not self.text:
            return result

        try:
            result["abc_id"] = self._extract_abc_id()
        except Exception as exc:
            logger.error(f"[AbcIdExtractor] Error: {exc}")

        return result

    def _extract_abc_id(self) -> Optional[str]:
        # Priority 1: Labelled form
        m = re.search(
            r"(?:ABC\s*ID|ABC\s*Number|ID\s*Number|Academic\s*Bank\s*(?:of\s*Credits\s*)?ID)"
            r"\s*[:\-]?\s*(\d[\d\s]{10,13}\d)",
            self.norm, re.IGNORECASE
        )
        if m:
            digits = re.sub(r"\s", "", m.group(1))
            if len(digits) == 12:
                return digits

        # Priority 2: Any standalone 12-digit number in the document
        # (ABC ID cards typically have only one 12-digit number)
        matches = re.findall(r"\b(\d{12})\b", self.norm)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            # If multiple, prefer the one after "ABC" keyword
            for i, m in enumerate(re.finditer(r"\b(\d{12})\b", self.norm)):
                context = self.norm[max(0, m.start()-30):m.start()].lower()
                if "abc" in context or "academic" in context:
                    return m.group(1)
            # Return first match as best guess
            return matches[0]

        # Priority 3: 12 digits with spaces (e.g. "1234 5678 9012")
        m2 = re.search(r"\b(\d{4})\s+(\d{4})\s+(\d{4})\b", self.norm)
        if m2:
            return f"{m2.group(1)}{m2.group(2)}{m2.group(3)}"

        return None
