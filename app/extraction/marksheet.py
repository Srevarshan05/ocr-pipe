# =============================================================================
# app/extraction/marksheet.py
# Fields: institution_name, board, register_number, year_of_passing,
#         total_marks, max_marks, percentage
# Handles both 10th (SSLC) and 12th (HSC) marksheets.
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


# Known Indian school board names and their canonical forms
BOARD_KEYWORDS = {
    # Tamil Nadu State Board
    "state board":           "Tamil Nadu State Board",
    "tamil nadu":            "Tamil Nadu State Board",
    "tamilnadu":             "Tamil Nadu State Board",
    "tn state":              "Tamil Nadu State Board",
    "matriculation":         "Tamil Nadu Matriculation Board",
    "sslc":                  "Tamil Nadu State Board",
    "higher secondary":      "Tamil Nadu HSC",
    "hsc":                   "Tamil Nadu HSC",
    "aissce":                "CBSE",
    "cbse":                  "CBSE",
    "central board":         "CBSE",
    "icse":                  "ICSE",
    "isc":                   "ISC",
    "council for the indian": "ICSE",
}


class MarksheetExtractor(BaseExtractor):
    """
    Extracts academic fields from 10th and 12th marksheet OCR text.

    Args:
        text:           OCR text for the marksheet document.
        expected_level: "tenth" or "hsc" — used as a hint for disambiguation
                        when the marksheet level is ambiguous.
    """

    def __init__(self, text: str, expected_level: str = "tenth"):
        super().__init__(text)
        self.expected_level = expected_level.lower()

    def extract(self) -> dict:
        result = {
            "institution_name": None,
            "board":            None,
            "register_number":  None,
            "year_of_passing":  None,
            "total_marks":      None,
            "max_marks":        None,
            "percentage":       None,
        }

        if not self.text:
            return result

        try:
            result["board"]            = self._extract_board()
            result["institution_name"] = self._extract_institution()
            result["register_number"]  = self._extract_register()
            result["year_of_passing"]  = self._extract_year_of_passing()
            result["total_marks"]      = self._extract_total_marks()
            result["max_marks"]        = self._extract_max_marks()
            result["percentage"]       = self._extract_percentage(
                result["total_marks"], result["max_marks"]
            )
        except Exception as exc:
            logger.error(f"[MarksheetExtractor-{self.expected_level}] Error: {exc}")

        return result

    def _extract_board(self) -> Optional[str]:
        """
        Detect the board from header text.
        Searches for known board keywords in the first 500 chars (header region).
        """
        header = self.norm[:500].lower()
        for keyword, canonical in BOARD_KEYWORDS.items():
            if keyword in header:
                # For Tamil Nadu docs, disambiguate SSLC vs HSC
                if canonical == "Tamil Nadu State Board" and self.expected_level == "hsc":
                    return "Tamil Nadu HSC"
                return canonical
        return None

    def _extract_institution(self) -> Optional[str]:
        """Extract school/institution name."""
        raw = self._find_label(
            "Name of the Institution",
            "Institution",
            "School Name",
            "Name of School",
            "Name of the School",
            "School",
        )
        if raw:
            # Remove trailing noise like register numbers
            raw = re.sub(r"\s+\d{5,}.*$", "", raw).strip()
            return raw.title() if len(raw) > 3 else None
        return None

    def _extract_register(self) -> Optional[str]:
        """Extract examination register number."""
        raw = self._find(
            r"(?:Register|Reg|Enrolment|Roll)\s*(?:No|Number|Num)\.?\s*[:\-]?\s*([A-Z0-9/\-]+)"
        )
        if raw and len(raw) >= 5:
            return raw
        # Fallback: bare number near "register" keyword
        m = re.search(
            r"(?:register|reg)[\s\w]{0,20}?(\d{5,12})",
            self.norm, re.IGNORECASE
        )
        return m.group(1) if m else None

    def _extract_year_of_passing(self) -> Optional[str]:
        """Extract year of passing (4-digit year near 'passing' or 'March/April')."""
        # Try labelled form first
        raw = self._find(
            r"(?:Year|Month and Year)\s*of\s*Passing\s*[:\-]?\s*"
            r"(?:(?:January|February|March|April|May|June|"
            r"July|August|September|October|November|December)\s*)?"
            r"((?:19|20)\d{2})"
        )
        if raw:
            return raw

        # Try near month names (common Tamil Nadu format: "MARCH 2021")
        m = re.search(
            r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|"
            r"JANUARY|FEBRUARY|MARCH|APRIL|JUNE|JULY|AUGUST|SEPTEMBER|"
            r"OCTOBER|NOVEMBER|DECEMBER)\s+(20\d{2}|19\d{2})",
            self.norm, re.IGNORECASE
        )
        if m:
            return m.group(1)

        return self._extract_year()

    def _extract_total_marks(self) -> Optional[int]:
        """Extract total marks obtained."""
        return self._extract_number(
            r"(?:Total|Marks\s*Obtained|Aggregate|Grand\s*Total)\s*"
            r"(?:Marks)?\s*[:\-]?\s*(\d{3,4})"
        )

    def _extract_max_marks(self) -> Optional[int]:
        """Extract maximum possible marks."""
        return self._extract_number(
            r"(?:Maximum|Max|Out\s*of|Total\s*Maximum)\s*"
            r"(?:Marks)?\s*[:\-]?\s*(\d{3,4})"
        )

    def _extract_percentage(
        self,
        total: Optional[int],
        maximum: Optional[int]
    ) -> Optional[float]:
        """
        Extract percentage. Priority:
          1. Printed percentage on marksheet
          2. Calculated from total/max if both available
        """
        # Try printed percentage
        raw = self._extract_float(
            r"(?:Percentage|Percent|%)\s*[:\-]?\s*([\d]{1,3}\.?\d{0,2})\s*%?"
        )
        if raw is not None and 0 <= raw <= 100:
            return raw

        # Reverse search: "91.20%" style
        m = re.search(r"([\d]{2,3}\.?\d{0,2})\s*%", self.norm)
        if m:
            try:
                val = float(m.group(1))
                if 0 < val <= 100:
                    return round(val, 2)
            except ValueError:
                pass

        # Calculate from marks
        return self._calculate_percentage(total, maximum)
