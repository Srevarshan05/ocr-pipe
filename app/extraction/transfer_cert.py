# =============================================================================
# app/extraction/transfer_cert.py
# Fields: student_name, father_name, mother_name, date_of_birth,
#         nationality, community, caste,
#         + optional: father_occupation, mother_occupation,
#           father_organization, mother_organization,
#           father_annual_income, parent_contact_number, parent_email_id
# =============================================================================

import re
from typing import Optional
from loguru import logger
from app.extraction.base import BaseExtractor


class TransferCertExtractor(BaseExtractor):
    """
    Extracts fields from Transfer Certificate (TC) OCR text.

    TC formats vary significantly between CBSE schools and TN state board
    schools, but most follow a labelled form format with clear field labels.

    This extractor tries multiple label variants for each field to handle
    the most common format variations.
    """

    def extract(self) -> dict:
        result = {
            "student_name":        None,
            "father_name":         None,
            "mother_name":         None,
            "gender":              None,
            "date_of_birth":       None,
            "nationality":         None,
            "community":           None,
            "caste":               None,
            # Optional fields — null if not in document
            "father_occupation":   None,
            "mother_occupation":   None,
            "father_organization": None,
            "mother_organization": None,
            "father_annual_income":None,
            "mother_annual_income":None,
            "parent_contact_number": None,
            "parent_email_id":     None,
        }

        if not self.text:
            return result

        try:
            result["student_name"]   = self._extract_student_name()
            result["father_name"]    = self._extract_father_name()
            result["mother_name"]    = self._extract_mother_name()
            result["gender"]         = self._extract_gender()
            result["date_of_birth"]  = self._extract_dob()
            result["nationality"]    = self._extract_nationality()
            result["community"]      = self._extract_community()
            result["caste"]          = self._extract_caste()
            # Optional
            result["father_occupation"]    = self._find_label("Father's Occupation", "Father Occupation", "Occupation of Father")
            result["mother_occupation"]    = self._find_label("Mother's Occupation", "Mother Occupation", "Occupation of Mother")
            result["father_organization"]  = self._find_label("Father's Organization", "Father Organization", "Organisation of Father")
            result["mother_organization"]  = self._find_label("Mother's Organization", "Mother Organization", "Organisation of Mother")
            result["father_annual_income"] = self._extract_income("father")
            result["mother_annual_income"] = self._extract_income("mother")
            result["parent_contact_number"]= self._extract_phone()
            result["parent_email_id"]      = self._extract_email()
        except Exception as exc:
            logger.error(f"[TransferCertExtractor] Error: {exc}")

        return result

    def _extract_student_name(self) -> Optional[str]:
        raw = self._find_label(
            "Name of the Pupil",
            "Name of the Student",
            "Name of Pupil",
            "Student Name",
            "Name",
        )
        return self._clean_name(raw)

    def _extract_father_name(self) -> Optional[str]:
        raw = self._find_label(
            "Father's Name",
            "Father Name",
            "Name of Father",
            "Father",
        )
        return self._clean_name(raw)

    def _extract_mother_name(self) -> Optional[str]:
        raw = self._find_label(
            "Mother's Name",
            "Mother Name",
            "Name of Mother",
            "Mother",
        )
        return self._clean_name(raw)

    def _extract_gender(self) -> Optional[str]:
        raw = self._find_label("Sex", "Gender")
        if raw:
            lower = raw.lower()
            if "male" in lower or "boy" in lower:
                return "Male"
            if "female" in lower or "girl" in lower:
                return "Female"
        # Fallback: scan for gender keywords
        m = re.search(r"\b(Male|Female|MALE|FEMALE)\b", self.norm)
        if m:
            return m.group(1).capitalize()
        return None

    def _extract_dob(self) -> Optional[str]:
        raw = self._find(
            r"(?:Date\s*of\s*Birth|DOB|D\.O\.B)\s*[:\-]?\s*"
            r"(\d{2}[/\-.]\d{2}[/\-.]\d{4})"
        )
        if raw:
            return re.sub(r"[-.]", "/", raw)
        return self._extract_date()

    def _extract_nationality(self) -> Optional[str]:
        raw = self._find_label("Nationality", "Nation")
        if raw:
            return raw.strip().title()
        # Default for Indian TCs
        if "india" in self.norm.lower():
            return "Indian"
        return None

    def _extract_community(self) -> Optional[str]:
        raw = self._find_label("Community", "Caste/Community")
        if raw:
            return self._normalise_community(raw)
        # Scan for known community abbreviations
        for abbr in ["BC", "MBC", "OBC", "SC", "ST", "OC", "FC", "BCM"]:
            if re.search(rf"\b{abbr}\b", self.norm):
                return abbr
        return None

    def _extract_caste(self) -> Optional[str]:
        # "Caste" label comes after "Community" in most TN TCs
        raw = self._find_label("Caste", "Sub-caste", "Sub Caste")
        return self._clean_name(raw)

    def _extract_income(self, parent: str) -> Optional[str]:
        """Extract annual income for father or mother."""
        labels = {
            "father": ["Father's Annual Income", "Annual Income of Father", "Father's Income"],
            "mother": ["Mother's Annual Income", "Annual Income of Mother", "Mother's Income"],
        }
        raw = self._find_label(*labels.get(parent, []))
        if raw:
            # Normalise: remove extra words, keep amount
            amount = re.sub(r"[^\d,./\-]", "", raw).strip()
            return amount if amount else raw.strip()
        return None

    def _extract_phone(self) -> Optional[str]:
        """Extract Indian mobile number (10 digits starting with 6-9)."""
        m = re.search(r"\b([6-9]\d{9})\b", self.norm)
        return m.group(1) if m else None

    def _extract_email(self) -> Optional[str]:
        """Extract email address if present."""
        m = re.search(
            r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
            self.norm
        )
        return m.group(0).lower() if m else None

    @staticmethod
    def _normalise_community(raw: str) -> str:
        """Map community strings to canonical abbreviations."""
        mapping = {
            "backward class":        "BC",
            "most backward class":   "MBC",
            "other backward class":  "OBC",
            "scheduled caste":       "SC",
            "scheduled tribe":       "ST",
            "open category":         "OC",
            "forward class":         "FC",
            "backward class muslim": "BCM",
        }
        lower = raw.strip().lower()
        for key, abbr in mapping.items():
            if key in lower:
                return abbr
        # Return original if known abbreviation already
        upper = raw.strip().upper()
        known_abbrs = {"BC", "MBC", "OBC", "SC", "ST", "OC", "FC", "BCM", "EWS"}
        if upper in known_abbrs:
            return upper
        return raw.strip().upper()
