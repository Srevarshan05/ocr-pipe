# =============================================================================
# app/extraction/aadhaar.py
# Fields: student_name, father_name, gender, date_of_birth,
#         aadhaar_number, permanent_address, nationality
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class AadhaarExtractor(BaseExtractor):
    """
    Extracts fields from Aadhaar card OCR text.

    Aadhaar card layouts (UIDAI):
      Front side: Name, DOB or Year of Birth, Gender, UID number
      Back side:  Address

    Common OCR challenges:
      - UID number split across lines: "1234 5678 9012" or "123456789012"
      - Gender may appear as "MALE" / "FEMALE" or "Male" / "Female"
      - DOB label variants: "DOB:", "Date of Birth:", "Year of Birth:"
      - Father name via "S/O" (Son of) or "D/O" (Daughter of) or "W/O" (Wife of)
      - Name appears on first non-header line — no explicit label
      - Address: everything after UID number on the back side
    """

    # Patterns compiled once at class level
    _UID_PATTERN    = re.compile(r"\b(\d{4})\s*(\d{4})\s*(\d{4})\b")
    _DOB_PATTERN    = re.compile(
        r"(?:DOB|Date\s*of\s*Birth)\s*[:\-]?\s*(\d{2}[/\-.]\d{2}[/\-.]\d{4})",
        re.IGNORECASE
    )
    _YOB_PATTERN    = re.compile(
        r"(?:Year\s*of\s*Birth)\s*[:\-]?\s*(\d{4})", re.IGNORECASE
    )
    _GENDER_PATTERN = re.compile(r"\b(MALE|FEMALE|Male|Female)\b")
    _SO_PATTERN     = re.compile(
        r"\b(?:S/O|D/O|W/O|Son of|Daughter of|Wife of)\s*[:\-]?\s*([A-Za-z ]+)",
        re.IGNORECASE
    )
    _GOVT_HEADERS   = {
        "government of india", "unique identification authority",
        "uidai", "आधार", "aadhaar", "आधार कार्ड"
    }

    def extract(self) -> dict:
        result = {
            "student_name":      None,
            "father_name":       None,
            "gender":            None,
            "date_of_birth":     None,
            "aadhaar_number":    None,
            "nationality":       "Indian",   # All Aadhaar holders are Indian citizens
            "permanent_address": None,
        }

        if not self.text:
            return result

        try:
            result["aadhaar_number"] = self._extract_uid()
            result["date_of_birth"]  = self._extract_dob()
            result["gender"]         = self._extract_gender()
            result["father_name"]    = self._extract_father_name()
            result["student_name"]   = self._extract_name()
            result["permanent_address"] = self._extract_address()
        except Exception as exc:
            logger.error(f"[AadhaarExtractor] Unexpected error: {exc}")

        return result

    def _extract_uid(self) -> Optional[str]:
        """Extract 12-digit UID, removing spaces."""
        m = self._UID_PATTERN.search(self.norm)
        if m:
            return f"{m.group(1)}{m.group(2)}{m.group(3)}"
        # Fallback: bare 12-digit number
        m2 = re.search(r"\b(\d{12})\b", self.norm)
        return m2.group(1) if m2 else None

    def _extract_dob(self) -> Optional[str]:
        """Extract date of birth. Handles DOB label and Year of Birth."""
        # Try labelled DOB first
        m = self._DOB_PATTERN.search(self.norm)
        if m:
            return self._normalise_date(m.group(1))
        # Year of birth only (older Aadhaar cards)
        m2 = self._YOB_PATTERN.search(self.norm)
        if m2:
            return m2.group(1)   # Return year string only
        return None

    def _extract_gender(self) -> Optional[str]:
        m = self._GENDER_PATTERN.search(self.norm)
        if m:
            return m.group(1).capitalize()
        return None

    def _extract_father_name(self) -> Optional[str]:
        """Extract father's name from S/O or D/O or C/O relationship tag."""
        m = self._SO_PATTERN.search(self.norm)
        if m:
            raw = m.group(1).strip()
            return self._clean_name(raw)
        return None

    def _extract_name(self) -> Optional[str]:
        """
        Extract student name.

        Strategy: Split text into lines. Skip known header lines and lines
        that match other fields (DOB, UID, gender, address keywords).
        The first remaining line with 2+ words is the name.
        """
        lines = [l.strip() for l in self.text.split("\n") if l.strip()]
        uid_val = self._extract_uid()

        for line in lines:
            lower = line.lower()

            # Skip known non-name lines
            if any(h in lower for h in self._GOVT_HEADERS):
                continue
            if re.search(r"\b\d{4}\s*\d{4}\s*\d{4}\b", line):
                continue  # UID line
            if re.search(r"\b(?:DOB|Date of Birth|Year of Birth)\b", line, re.IGNORECASE):
                continue
            if re.search(r"\b(?:MALE|FEMALE)\b", line, re.IGNORECASE):
                continue
            if re.search(r"\b(?:S/O|D/O|W/O)\b", line, re.IGNORECASE):
                continue
            if re.search(r"\d{4,}", line):  # Lines with long numbers (address pin etc)
                continue
            if len(line.split()) < 2:
                continue

            # Remaining candidate — clean and return
            return self._clean_name(line)

        return None

    def _extract_address(self) -> Optional[str]:
        """
        Extract permanent address.
        Address typically appears after the UID number, spanning multiple lines.
        """
        # Find position of UID in text
        m = self._UID_PATTERN.search(self.text)
        if not m:
            return None

        after_uid = self.text[m.end():].strip()
        lines = [l.strip() for l in after_uid.split("\n") if l.strip()]

        # Collect lines until we hit something that looks like a footer
        address_lines = []
        for line in lines:
            lower = line.lower()
            if any(h in lower for h in self._GOVT_HEADERS):
                break
            if re.search(r"\b(?:MALE|FEMALE|DOB|Date of Birth)\b", line, re.IGNORECASE):
                break
            address_lines.append(line)

        if address_lines:
            return ", ".join(address_lines)
        return None

    @staticmethod
    def _normalise_date(date_str: str) -> str:
        """Convert date separators to / and return DD/MM/YYYY."""
        return re.sub(r"[-.]", "/", date_str)
