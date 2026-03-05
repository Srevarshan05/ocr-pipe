# =============================================================================
# app/extraction/srmjee.py
# Fields: srmjee_rank, srmjee_score
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class SrmjeeExtractor(BaseExtractor):
    """
    Extracts rank and score from the SRMJEEE (SRM Joint Engineering Entrance
    Examination) scorecard.

    Scorecard layout:
      - Header: "SRMJEEE" / "SRM Joint Engineering Entrance Examination"
      - Candidate name, application number
      - Overall Rank: <number>
      - Score: <float>
      - Category Rank (optional)
      - Phase (Phase 1 / Phase 2) — not extracted
    """

    def extract(self) -> dict:
        result = {
            "srmjee_rank":  None,
            "srmjee_score": None,
        }

        if not self.text:
            return result

        try:
            result["srmjee_rank"]  = self._extract_rank()
            result["srmjee_score"] = self._extract_score()
        except Exception as exc:
            logger.error(f"[SrmjeeExtractor] Error: {exc}")

        return result

    def _extract_rank(self) -> Optional[int]:
        """
        Extract overall rank. Prefer "Overall Rank" label over
        "Category Rank" or "State Rank".
        """
        # Priority 1: "Overall Rank" label
        m = re.search(
            r"Overall\s*Rank\s*[:\-]?\s*(\d{1,7})",
            self.norm, re.IGNORECASE
        )
        if m:
            return int(m.group(1))

        # Priority 2: Generic "Rank" label (but not "Category" or "State")
        for match in re.finditer(
            r"(?<!Category\s)(?<!State\s)Rank\s*[:\-]?\s*(\d{1,7})",
            self.norm, re.IGNORECASE
        ):
            return int(match.group(1))

        # Priority 3: Any rank-like number after "SRMJEE" context
        m2 = re.search(
            r"(?:SRMJEEE?|SRM\s*JEE)\s*[\s\S]{0,100}?Rank\s*[:\-]?\s*(\d{1,7})",
            self.norm, re.IGNORECASE
        )
        if m2:
            return int(m2.group(1))

        return None

    def _extract_score(self) -> Optional[float]:
        """
        Extract total score. Handles integer and decimal scores.
        """
        # Labelled form: "Score : 138.50" or "Total Score: 138"
        m = re.search(
            r"(?:Total\s*)?Score\s*[:\-]?\s*([\d]{1,4}\.?\d{0,2})",
            self.norm, re.IGNORECASE
        )
        if m:
            try:
                return round(float(m.group(1)), 2)
            except ValueError:
                pass

        # Marks form: "Total Marks : 138.50"
        m2 = re.search(
            r"(?:Total\s*)?Marks\s*(?:Obtained)?\s*[:\-]?\s*([\d]{1,4}\.?\d{0,2})",
            self.norm, re.IGNORECASE
        )
        if m2:
            try:
                val = float(m2.group(1))
                # SRMJEE max is 480 — sanity check
                if 0 < val <= 480:
                    return round(val, 2)
            except ValueError:
                pass

        return None
