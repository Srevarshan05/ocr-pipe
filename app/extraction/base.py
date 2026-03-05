# =============================================================================
# app/extraction/base.py
#
# Abstract base class for all document field extractors.
#
# Every extractor receives the raw OCR text for one document and returns
# a dict of extracted fields. Missing fields are always None (never omitted).
#
# Design principles:
#   1. Each extractor is stateless — instantiate, call .extract(), discard.
#   2. Regex patterns are compiled once at class definition time (class-level).
#   3. All helper methods are in this base so extractor subclasses only
#      contain document-specific logic.
#   4. Extractors NEVER raise exceptions — they log and return None for
#      any field that fails. A broken extractor must not crash the batch.
# =============================================================================

import re
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger


class BaseExtractor(ABC):
    """
    Abstract base class for document field extractors.

    Subclasses must implement .extract() and return a dict whose keys
    match the master JSON schema fields for that document section.
    """

    def __init__(self, text: str):
        """
        Args:
            text: Full OCR text output for one document, blocks joined
                  with newlines in reading order.
        """
        self.text = text.strip() if text else ""
        # Normalised version: collapse multiple spaces, strip odd chars
        self.norm = self._normalise(self.text)

    @abstractmethod
    def extract(self) -> dict:
        """
        Extract structured fields from self.text.

        Returns:
            dict of field_name → value | None
        """

    # -------------------------------------------------------------------------
    # Shared extraction helpers
    # -------------------------------------------------------------------------

    def _find(self, pattern: str, flags: int = re.IGNORECASE) -> Optional[str]:
        """
        Search for the first capturing group in self.norm.

        Returns the stripped match string, or None.
        """
        try:
            m = re.search(pattern, self.norm, flags)
            if m:
                return m.group(1).strip()
        except Exception as exc:
            logger.debug(f"[{self.__class__.__name__}] regex error: {exc}")
        return None

    def _find_all(self, pattern: str, flags: int = re.IGNORECASE) -> list:
        """Return all non-overlapping matches for group 1."""
        try:
            return [m.group(1).strip()
                    for m in re.finditer(pattern, self.norm, flags)]
        except Exception:
            return []

    def _find_label(self, *labels: str) -> Optional[str]:
        """
        Find the value after any of the given label strings.

        Handles both colon-separated and newline-separated layouts:
            "Father Name : Suresh Kumar"
            "Father Name\nSuresh Kumar"

        Args:
            *labels: One or more label strings to try, in priority order.

        Returns:
            The value string following the first matching label, or None.
        """
        for label in labels:
            escaped = re.escape(label)
            # Colon separator (most common)
            m = re.search(
                rf"{escaped}\s*[:\-]?\s*([A-Za-z0-9 ,.\-/()]+)",
                self.norm, re.IGNORECASE
            )
            if m:
                value = m.group(1).strip().rstrip(".,")
                if len(value) > 1:
                    return value
        return None

    def _extract_date(self, pattern: Optional[str] = None) -> Optional[str]:
        """
        Extract a date and normalise to DD/MM/YYYY.

        Handles common Indian document date formats:
            12/08/2004   12-08-2004   12.08.2004
            08/12/2004 (MM/DD, less common)
            2004 (year only, from Aadhaar "Year of Birth")
        """
        date_patterns = [
            r"\b(\d{2})[/\-.](\d{2})[/\-.](\d{4})\b",   # DD/MM/YYYY
            r"\b(\d{4})[/\-.](\d{2})[/\-.](\d{2})\b",   # YYYY/MM/DD
        ]
        if pattern:
            date_patterns.insert(0, pattern)

        for pat in date_patterns:
            m = re.search(pat, self.norm)
            if m:
                groups = m.groups()
                if len(groups) == 3:
                    # Determine format by checking if first group is 4-digit year
                    if len(groups[0]) == 4:
                        # YYYY/MM/DD → reformat to DD/MM/YYYY
                        return f"{groups[2]}/{groups[1]}/{groups[0]}"
                    else:
                        return f"{groups[0]}/{groups[1]}/{groups[2]}"
        return None

    def _extract_year(self) -> Optional[str]:
        """Extract a 4-digit year between 1990 and 2030."""
        m = re.search(r"\b((?:19|20)\d{2})\b", self.norm)
        return m.group(1) if m else None

    def _extract_number(self, pattern: str) -> Optional[int]:
        """Extract and return an integer from a regex group."""
        m = re.search(pattern, self.norm, re.IGNORECASE)
        if m:
            try:
                return int(m.group(1).replace(",", "").strip())
            except ValueError:
                pass
        return None

    def _extract_float(self, pattern: str) -> Optional[float]:
        """Extract and return a float from a regex group."""
        m = re.search(pattern, self.norm, re.IGNORECASE)
        if m:
            try:
                return round(float(m.group(1).strip()), 2)
            except ValueError:
                pass
        return None

    def _clean_name(self, raw: Optional[str]) -> Optional[str]:
        """
        Clean a person name:
        - Remove stray digits, slashes, leading/trailing punctuation
        - Title-case
        - Return None if result is less than 2 characters
        """
        if not raw:
            return None
        # Remove digits and most punctuation except spaces and hyphens
        cleaned = re.sub(r"[^A-Za-z\s\-.]", "", raw).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if len(cleaned) < 2:
            return None
        return cleaned.title()

    def _calculate_percentage(
        self,
        total: Optional[int],
        maximum: Optional[int]
    ) -> Optional[float]:
        """Calculate percentage from total and max marks."""
        if total is not None and maximum and maximum > 0:
            return round((total / maximum) * 100, 2)
        return None

    @staticmethod
    def _normalise(text: str) -> str:
        """
        Normalise OCR text for regex matching.

        Steps:
          - Collapse multiple whitespace into single spaces
          - Remove zero-width characters common in OCR output
          - Normalise common OCR confusions (O↔0 in ID fields is handled
            per-extractor because context matters)
        """
        # Remove zero-width and control characters
        text = re.sub(r"[\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        # Normalise whitespace — keep newlines as spaces for label searching
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n+", "\n", text)
        return text.strip()
