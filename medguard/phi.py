"""PHI/PII detection and de-identification.

Three layers, because no single detector catches everything:

1. Pattern recognizers for structured identifiers (SSN, MRN, phone, email,
   street address, ZIP, dates).
2. Known-identifier matching against the master patient index (MPI). A health
   system already knows its patients' names, cities and facilities, so it can
   look for them directly instead of hoping NER finds them.
3. spaCy named-entity recognition (through Presidio) for names and places the
   index does not know about, such as a relative mentioned in a note.

Replacements follow the HIPAA Safe Harbor identifier list: names, geographic
units smaller than a state, contact details, record numbers and dates.
Dates are either shifted by a secret per-patient offset (keeps intervals
between events, as research datasets like MIMIC do) or cut to the year.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import SpacyRecognizer

from medguard.config import DATE_MODE, DEID_SECRET, DIRECTORY_PATH, MPI_PATH

# Label shown in place of each identifier type.
TOKENS = {
    "PATIENT_NAME": "[PATIENT]",
    "PERSON": "[PERSON]",
    "LOCATION": "[LOCATION]",
    "FACILITY": "[FACILITY]",
    "STREET_ADDRESS": "[ADDRESS]",
    "ZIP": "[ZIP]",
    "PHONE_NUMBER": "[PHONE]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "US_SSN": "[SSN]",
    "MRN": "[MRN]",
}

STREET_SUFFIXES = (
    "Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|"
    "Terrace|Parkway|Pkwy|Highway|Hwy|Circle|Square|Trail|Skyway|Gateway|Crossing|Mill|"
    "Rapid|Rapids|Light|Lights|Corner|Corners|Station|Ville|View|Ridge|Hollow|Hill|Hills|"
    "Port|Run|Path|Walk|Row|Green|Park|Loop|Key|Glen|Haven|Landing|Manor|Meadow|Grove|"
    "Heights|Junction|Spur|Bypass|Extension|Branch|Burg|Camp|Cape|Center|Club|Common|"
    "Creek|Crest|Dale|Dam|Divide|Estate|Fall|Falls|Ferry|Field|Flat|Ford|Forest|Forge|"
    "Fork|Fort|Garden|Harbor|Inlet|Island|Isle|Knoll|Lake|Lock|Lodge|Mall|Mission|"
    "Motorway|Mount|Mountain|Neck|Orchard|Oval|Pass|Pike|Pine|Plain|Plaza|Point|Prairie|"
    "Radial|Ranch|Rest|River|Shoal|Shore|Spring|Springs|Stream|Summit|Throughway|Trace|"
    "Track|Tunnel|Turnpike|Underpass|Union|Valley|Viaduct|Vista|Well|Wells|Wall|Annex|"
    "Arcade|Bluff|Bottom|Bridge|Brook|Causeway|Cliff|Course|Cove|Curve|Expressway|"
    "Freeway|Overpass|Ramp|Route|Shoals|Alley"
)

PATTERNS = [
    PatternRecognizer(supported_entity="EMAIL_ADDRESS", name="email",
                      patterns=[Pattern("email", r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", 0.95)]),
    PatternRecognizer(supported_entity="US_SSN", name="ssn",
                      patterns=[Pattern("ssn", r"\b\d{3}-\d{2}-\d{4}\b", 0.9)]),
    PatternRecognizer(supported_entity="PHONE_NUMBER", name="phone",
                      patterns=[Pattern("phone_paren", r"\(\d{3}\)\s?\d{3}-\d{4}", 0.9),
                                Pattern("phone_dash", r"\b\d{3}[-.]\d{3}[-.]\d{4}\b", 0.85)]),
    PatternRecognizer(supported_entity="MRN", name="mrn",
                      patterns=[Pattern("mrn", r"(?<=MRN )\d{6,10}\b|(?<=MRN: )\d{6,10}\b|(?<=MRN:)\d{6,10}\b", 0.95)]),
    PatternRecognizer(supported_entity="STREET_ADDRESS", name="street",
                      patterns=[Pattern("street",
                                        r"\b\d{1,6}\s+(?:[A-Z][A-Za-z'.-]*\s+){0,4}(?:%s)\b"
                                        r"(?:\s+(?:Unit|Apt|Apartment|Suite|Ste)\.?\s*#?\w+)?" % STREET_SUFFIXES,
                                        0.85)]),
    PatternRecognizer(supported_entity="STREET_ADDRESS", name="labeled_address",
                      patterns=[Pattern("labeled", r"(?<=Address: )[^,\n]{4,60}", 0.9)]),
    # ZIP only right after a two-letter state, so 5-digit clinical codes are left alone.
    PatternRecognizer(supported_entity="ZIP", name="zip",
                      patterns=[Pattern("zip", r"(?<=\b[A-Z]{2} )\d{5}(?:-\d{4})?\b", 0.9)]),
    PatternRecognizer(supported_entity="DATE", name="date",
                      patterns=[Pattern("iso", r"\b(?:19|20)\d{2}-[01]\d-[0-3]\d\b", 0.9),
                                Pattern("us", r"\b[01]?\d/[0-3]?\d/(?:19|20)\d{2}\b", 0.9)]),
]

AGE_OVER_89 = re.compile(r"\b(age|aged)\s+(9\d|1[0-4]\d)\b", re.IGNORECASE)


@dataclass
class Finding:
    entity: str
    start: int
    end: int
    source: str  # pattern | mpi | ner


@dataclass
class RedactionResult:
    text: str
    findings: list[Finding] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.findings:
            out[f.entity] = out.get(f.entity, 0) + 1
        return out


def pseudo_id(patient_id: str) -> str:
    """Stable pseudonymous patient ID. Without the secret it cannot be reversed."""
    return "PT-" + hmac.new(DEID_SECRET.encode(), patient_id.encode(), hashlib.sha256).hexdigest()[:8].upper()


def date_offset(patient_id: str) -> int:
    """Secret per-patient shift of 30 to 395 days into the past."""
    h = hmac.new(DEID_SECRET.encode(), ("date" + patient_id).encode(), hashlib.sha256).hexdigest()
    return 30 + int(h, 16) % 366


def _shift_date(raw: str, patient_id: str | None, mode: str) -> str:
    fmt = "%Y-%m-%d" if "-" in raw else "%m/%d/%Y"
    try:
        dt = datetime.strptime(raw, fmt)
    except ValueError:
        return "[DATE]"
    if mode == "year" or patient_id is None:
        return str(dt.year)
    return (dt - timedelta(days=date_offset(patient_id))).strftime(fmt)


class Deidentifier:
    def __init__(self, mpi: dict[str, dict] | None = None, date_mode: str = DATE_MODE):
        self.mpi = mpi if mpi is not None else (json.loads(MPI_PATH.read_text()) if MPI_PATH.exists() else {})
        self.date_mode = date_mode
        self.analyzer = _analyzer()
        self._build_known_identifiers()

    # -- known identifiers from the master patient index --------------------------------
    def _build_known_identifiers(self) -> None:
        names, places, facilities, streets, full_names = set(), set(), set(), set(), set()
        for p in self.mpi.values():
            if p.get("first") and p.get("last"):
                full_names.add(f"{p['first']} {p['last']}")
            if p.get("street"):
                streets.add(p["street"])
            names.update(x for x in (p.get("first"), p.get("last")) if x and len(x) > 1)
            places.update(x for x in (p.get("city"), p.get("county")) if x)
        self.clinical_vocab: set[str] = set()
        if DIRECTORY_PATH.exists():
            directory = json.loads(DIRECTORY_PATH.read_text())
            self.clinical_vocab = set(directory.get("clinical_vocab", []))
            for prov in directory.get("providers", []):
                names.update(w for w in prov.split() if len(w) > 1)
                if " " in prov:
                    full_names.add(prov)
            facilities.update(directory.get("facilities", []))
            places.update(directory.get("facility_cities", []))
        # A name that is also a clinical word (for example a drug brand) is only redacted
        # when it is the current patient's own name, so drug names survive.
        names = {n for n in names if n.lower() not in self.clinical_vocab}
        self.known_names, self.known_places, self.known_facilities = names, places, facilities
        self._name_re = _word_union(names)
        self._place_re = _word_union(places)
        self._fac_re = _word_union(facilities)
        self._street_re = _word_union(streets)
        # Full names are matched as exact phrases, even when one word is also a clinical term.
        self._fullname_re = _word_union(full_names)

    def add_known(self, names=(), places=(), facilities=()) -> None:
        """Register more identifiers, such as provider names and facility names."""
        self.known_names.update(n for n in names if n and len(n) > 1)
        self.known_places.update(p for p in places if p)
        self.known_facilities.update(f for f in facilities if f)
        self._name_re = _word_union(self.known_names)
        self._place_re = _word_union(self.known_places)
        self._fac_re = _word_union(self.known_facilities)

    # -- detection ---------------------------------------------------------------------
    def detect(self, text: str, use_ner: bool = True, patient_id: str | None = None) -> list[Finding]:
        findings: list[Finding] = []
        entities = ["US_SSN", "PHONE_NUMBER", "MRN", "STREET_ADDRESS", "ZIP", "DATE", "EMAIL_ADDRESS"]
        if use_ner:
            entities += ["PERSON", "LOCATION"]
        for r in self.analyzer.analyze(text=text, language="en", entities=entities):
            src = "ner" if r.entity_type in ("PERSON", "LOCATION") else "pattern"
            if src == "ner":
                span = text[r.start:r.end]
                if "\n" in span:  # NER spans must not cross lines
                    r.end = r.start + span.index("\n")
                    span = text[r.start:r.end]
                if not self._plausible_ner(span):
                    continue
            findings.append(Finding(r.entity_type, r.start, r.end, src))
        for rx, ent in ((getattr(self, "_fullname_re", None), "PERSON"),
                        (getattr(self, "_street_re", None), "STREET_ADDRESS"),
                        (getattr(self, "_fac_re", None), "FACILITY"),
                        (self._place_re, "LOCATION"), (self._name_re, "PERSON")):
            if rx is None:
                continue
            for m in rx.finditer(text):
                findings.append(Finding(ent, m.start(), m.end(), "mpi"))
        own_rx = self._own_name_re(patient_id)
        if own_rx is not None:
            for m in own_rx.finditer(text):
                findings.append(Finding("PERSON", m.start(), m.end(), "mpi"))
        return _resolve_overlaps(findings)

    def _own_name_re(self, patient_id: str | None) -> re.Pattern | None:
        if not patient_id or patient_id not in self.mpi:
            return None
        p = self.mpi[patient_id]
        return _word_union([x for x in (p.get("first"), p.get("last")) if x and len(x) > 1])

    def _plausible_ner(self, span: str) -> bool:
        if not _plausible_ner(span):
            return False
        words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", span)]
        clinical = sum(w in self.clinical_vocab for w in words)
        # Skip spans that are mostly clinical words, such as "Started Aspirin".
        return not (words and clinical * 2 >= len(words))

    # -- redaction ---------------------------------------------------------------------
    def redact(self, text: str, patient_id: str | None = None, shift_dates: bool = True,
               use_ner: bool = True) -> RedactionResult:
        findings = self.detect(text, use_ner=use_ner, patient_id=patient_id)
        own = set()
        if patient_id and patient_id in self.mpi:
            p = self.mpi[patient_id]
            own = {p.get("first", ""), p.get("last", ""), f"{p.get('first', '')} {p.get('last', '')}"}
        out, last = [], 0
        kept: list[Finding] = []
        for f in findings:
            span = text[f.start:f.end]
            if f.entity == "DATE":
                if not shift_dates:
                    continue
                repl = _shift_date(span, patient_id, self.date_mode)
            elif f.entity == "PERSON":
                parts = set(span.split())
                repl = TOKENS["PATIENT_NAME"] if (span in own or parts & own) else TOKENS["PERSON"]
            else:
                repl = TOKENS.get(f.entity, f"[{f.entity}]")
            out.append(text[last:f.start])
            out.append(repl)
            last = f.end
            kept.append(f)
        out.append(text[last:])
        red = "".join(out)
        red = AGE_OVER_89.sub(lambda m: f"{m.group(1)} 90+", red)
        return RedactionResult(red, kept)

    def scan(self, text: str) -> list[Finding]:
        """Find identifiers without changing the text (used on model output)."""
        return [f for f in self.detect(text) if f.entity != "DATE"]


# -- helpers ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    })
    registry = RecognizerRegistry()
    registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON", "LOCATION"]))
    for r in PATTERNS:
        registry.add_recognizer(r)
    return AnalyzerEngine(nlp_engine=provider.create_engine(), registry=registry, supported_languages=["en"])


def _word_union(words) -> re.Pattern | None:
    words = sorted({w for w in words if w}, key=len, reverse=True)
    if not words:
        return None
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z])")


# Words that spaCy's small model sometimes tags as names or places in clinical text.
_CLINICAL_HINTS = re.compile(
    r"(?i)\b(mg|ml|tablet|capsule|injection|vaccine|syndrome|disease|disorder|finding|procedure|"
    r"therapy|regime|test|panel|assay|screening|history|visit|note|list|active|resolved|stopped|"
    r"patient|provider|facility|dr|plan|assessment|measurements|sex|status|allergy|allergies|"
    r"pressure|rate|index|count|level|score|mass|blood|serum|plasma|urine|oral|topical|"
    r"hospital|clinic|medical|center|outpatient|inpatient|emergency|wellness|ambulatory|"
    r"glucose|cholesterol|hemoglobin|sodium|potassium|calcium|chloride|creatinine|protein|"
    r"insulin|influenza|covid|sars|hepatitis|tetanus|dtap|mmr|hib|ipv|pcv|"
    r"vitals|labs|immunization|care|registration|face|sheet|race|ethnicity|marital|email|"
    r"phone|address|mrn|dob|ssn|nka|known|reaction|severity|mild|moderate|severe)\b")


def _plausible_ner(span: str) -> bool:
    span = span.strip()
    if len(span) < 2 or span.isupper() or any(ch.isdigit() for ch in span):
        return False
    if _CLINICAL_HINTS.search(span):
        return False
    return span[0].isupper()


_PRIORITY = {"mpi": 3, "pattern": 2, "ner": 1}


def _resolve_overlaps(findings: list[Finding]) -> list[Finding]:
    findings.sort(key=lambda f: (f.start, -(f.end - f.start), -_PRIORITY[f.source]))
    out: list[Finding] = []
    for f in findings:
        if out and f.start < out[-1].end:
            prev = out[-1]
            longer = (f.end - f.start) > (prev.end - prev.start)
            if longer or (f.end - f.start == prev.end - prev.start and _PRIORITY[f.source] > _PRIORITY[prev.source]):
                out[-1] = Finding(f.entity, min(f.start, prev.start), max(f.end, prev.end), f.source)
            else:
                out[-1] = Finding(prev.entity, prev.start, max(f.end, prev.end), prev.source)
            continue
        out.append(f)
    return out
