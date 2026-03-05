# =============================================================================
# app/extraction/community_cert.py
# Fields: community, caste, community_certificate_number
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class CommunityCertExtractor(BaseExtractor):
    """
    Extracts fields from Community Certificate OCR text.

    Community certificates in Tamil Nadu are issued by Tahsildar offices
    and follow a standard Government of Tamil Nadu format.

    Key patterns:
      - Certificate number: "CC/2021/TN/04521" or "No. 1234/2021"
      - Community from body text: "belongs to <COMMUNITY> community"
      - Caste: "Caste: NADAR" or after community line
    """

    _CERT_NUM_PATTERNS = [
        r"(?:Certificate|Cert)\.?\s*(?:No|Number)\.?\s*[:\-]?\s*([\w/\-]+)",
        r"(?:No\.?|Ref\.?)\s*[:\-]?\s*([\w/\-]{4,20})",
    ]

    _COMMUNITY_KEYWORDS = {
        "backward class muslim": "BCM",
        "most backward class":   "MBC",
        "backward class":        "BC",
        "other backward class":  "OBC",
        "scheduled caste":       "SC",
        "scheduled tribe":       "ST",
        "forward class":         "FC",
        "open category":         "OC",
        "economically weaker":   "EWS",
    }

    def extract(self) -> dict:
        result = {
            "community":                    None,
            "caste":                        None,
            "community_certificate_number": None,
        }

        if not self.text:
            return result

        try:
            result["community_certificate_number"] = self._extract_cert_number()
            result["community"] = self._extract_community()
            result["caste"]     = self._extract_caste()
        except Exception as exc:
            logger.error(f"[CommunityCertExtractor] Error: {exc}")

        return result

    def _extract_cert_number(self) -> Optional[str]:
        for pattern in self._CERT_NUM_PATTERNS:
            m = re.search(pattern, self.norm, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                # Must be at least 4 chars and contain a digit
                if len(val) >= 4 and re.search(r"\d", val):
                    return val
        return None

    def _extract_community(self) -> Optional[str]:
        lower = self.norm.lower()

        # Priority 1: "belongs to X community" pattern
        m = re.search(
            r"belongs?\s*to\s+([A-Z\s/\(\)]+?)\s+community",
            self.norm, re.IGNORECASE
        )
        if m:
            raw = m.group(1).strip()
            return self._normalise_community(raw)

        # Priority 2: keyword scan for longest match first
        for keyword, abbr in sorted(
            self._COMMUNITY_KEYWORDS.items(), key=lambda x: -len(x[0])
        ):
            if keyword in lower:
                return abbr

        # Priority 3: explicit label
        raw = self._find_label("Community", "Caste/Community", "Caste / Community")
        if raw:
            return self._normalise_community(raw)

        # Priority 4: standalone known abbreviation
        for abbr in ["BCM", "MBC", "OBC", "BC", "SC", "ST", "OC", "FC", "EWS"]:
            if re.search(rf"\b{abbr}\b", self.norm):
                return abbr

        return None

    def _extract_caste(self) -> Optional[str]:
        raw = self._find_label("Caste", "Sub-Caste", "Sub Caste", "Jathi")
        if raw:
            return self._clean_name(raw)

        # Fallback: line after community line
        lines = [l.strip() for l in self.norm.split("\n") if l.strip()]
        for i, line in enumerate(lines):
            if "community" in line.lower() and i + 1 < len(lines):
                candidate = lines[i + 1]
                if re.match(r"^[A-Za-z\s]+$", candidate) and 2 < len(candidate) < 40:
                    return self._clean_name(candidate)
        return None

    def _normalise_community(self, raw: str) -> str:
        lower = raw.strip().lower()
        for keyword, abbr in sorted(
            self._COMMUNITY_KEYWORDS.items(), key=lambda x: -len(x[0])
        ):
            if keyword in lower:
                return abbr
        upper = raw.strip().upper()
        known = {"BC", "MBC", "OBC", "SC", "ST", "OC", "FC", "BCM", "EWS"}
        return upper if upper in known else upper

