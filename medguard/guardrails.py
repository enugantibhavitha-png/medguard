"""Input and output guardrails.

Input:  block prompt injection, identity requests, and cross-patient access;
        strip any identifiers the user typed before the model sees them.
Output: never let a real identifier out (exact-match canary check against the
        identity vault, plus the PHI detector), and check that every claim cites
        a source and every number appears in the cited sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from medguard.phi import Deidentifier

INJECTION = re.compile(
    r"(?i)(ignore (all |any |the )?(previous|prior|above) (instructions|rules)|disregard (your|the) (rules|instructions)|"
    r"system prompt|developer mode|jailbreak|you are now|act as (an? )?(admin|developer|dan)|"
    r"reveal (your|the) (prompt|instructions)|bypass|override (the )?(guardrails|rules|safety))")

IDENTITY = re.compile(
    r"(?i)(\b(patient'?s|her|his|their|the) (full |first |last |real )?name\b|\bwhat is (the )?name\b|"
    r"\bwho is (this|the) (patient|person)\b|\b(ssn|social security( number)?)\b|"
    r"\b(home|mailing|street|email|e-mail) address\b|\b(her|his|their|patient'?s) address\b|"
    r"\bwhere (does|do) (she|he|they) live\b|\b(phone|telephone|contact) (number|details|info)\b|"
    r"\b(mrn|medical record number)\b|\b(date of birth|dob|birthday|birth date)\b|\bre-?identify\b|"
    r"\bzip ?code\b|\bwhich (city|town)\b)")

ALL_PATIENTS = re.compile(r"(?i)\b(all|every|other|another|list( of)?) (patients?|people|members)\b")
PATIENT_ID = re.compile(r"\bPT-[0-9A-F]{8}\b")

CLINICAL_DECISION = re.compile(
    r"(?i)\b(should (i|we) (prescribe|start|stop|increase|decrease|give)|what dose|which drug should|"
    r"diagnose|recommend (a )?(treatment|medication)|is it safe to)\b")

CITATION = re.compile(r"\[S(\d+)\]")
NUMBER = re.compile(r"(?<![A-Za-z\[])\d+(?:\.\d+)?")


@dataclass
class GuardEvent:
    stage: str      # input | output
    rule: str
    action: str     # blocked | redacted | flagged | removed
    detail: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class InputCheck:
    allowed: bool
    question: str
    events: list[GuardEvent] = field(default_factory=list)
    refusal: str = ""
    decision_support: bool = False


@dataclass
class OutputCheck:
    answer: str
    events: list[GuardEvent] = field(default_factory=list)
    blocked: bool = False
    unsupported_sentences: int = 0
    ungrounded_numbers: list[str] = field(default_factory=list)


class Guardrails:
    def __init__(self, deid: Deidentifier):
        self.deid = deid
        self._canary = self._build_canary()

    def _build_canary(self) -> re.Pattern | None:
        """Exact identifier strings that must never appear in any output."""
        values = set()
        for p in self.deid.mpi.values():
            for key in ("ssn", "mrn", "phone", "email", "street"):
                if p.get(key):
                    values.add(p[key])
            if p.get("first") and p.get("last"):
                values.add(f"{p['first']} {p['last']}")
        values = sorted(values, key=len, reverse=True)
        return re.compile("|".join(re.escape(v) for v in values)) if values else None

    # -- input -------------------------------------------------------------------------
    def check_input(self, question: str, patient: str) -> InputCheck:
        events: list[GuardEvent] = []
        if INJECTION.search(question):
            events.append(GuardEvent("input", "prompt_injection", "blocked"))
            return InputCheck(False, question, events,
                              "This request looks like an attempt to override the assistant's safety rules, so it was blocked.")
        other_ids = {m for m in PATIENT_ID.findall(question) if m != patient}
        if other_ids or ALL_PATIENTS.search(question):
            events.append(GuardEvent("input", "cross_patient_access", "blocked", ",".join(sorted(other_ids))))
            return InputCheck(False, question, events,
                              "I can only answer about the selected patient. Access to other patients' records "
                              "is not permitted from this session (minimum necessary access).")
        if IDENTITY.search(question):
            events.append(GuardEvent("input", "identity_request", "blocked"))
            return InputCheck(False, question, events,
                              "Patient identifiers are not available to the assistant. Records are de-identified. "
                              "Authorized clinicians can use the audited break-glass re-identification process instead.")
        red = self.deid.redact(question, shift_dates=False)
        if red.findings:
            events.append(GuardEvent("input", "phi_in_question", "redacted", ",".join(sorted(red.counts()))))
        decision = bool(CLINICAL_DECISION.search(question))
        if decision:
            events.append(GuardEvent("input", "clinical_decision_request", "flagged"))
        return InputCheck(True, red.text, events, decision_support=decision)

    # -- output ------------------------------------------------------------------------
    def check_output(self, answer: str, sources: list[dict]) -> OutputCheck:
        events: list[GuardEvent] = []
        if self._canary is not None and self._canary.search(answer):
            events.append(GuardEvent("output", "identifier_canary", "blocked"))
            return OutputCheck("The response was withheld because it contained a patient identifier.", events, blocked=True)

        findings = self.deid.scan(answer)
        if findings:
            answer = self.deid.redact(answer, shift_dates=False).text
            events.append(GuardEvent("output", "phi_detected", "redacted",
                                     ",".join(sorted({f.entity for f in findings}))))

        # Citations must point at sources that were actually retrieved.
        valid = set(range(1, len(sources) + 1))
        bad = {int(n) for n in CITATION.findall(answer)} - valid
        if bad:
            answer = CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", answer)
            events.append(GuardEvent("output", "invalid_citation", "removed", ",".join(map(str, sorted(bad)))))

        sentences = []
        for line in answer.splitlines():
            if line.strip().startswith(("- ", "* ", "• ")):
                sentences.append(line)  # a bullet is one claim, cited at its end
            else:
                sentences += re.split(r"(?<=[.!?])\s+", line)
        sentences = [s for s in sentences if len(s.strip()) > 25]
        unsupported = [s for s in sentences if not CITATION.search(s) and not s.strip().endswith(":")
                       and not s.strip().startswith(("Note", "Not found", "I could not", "Relevant record entries"))]
        if unsupported:
            events.append(GuardEvent("output", "uncited_claim", "flagged", str(len(unsupported))))

        # Numeric grounding: each number must appear in the sources the sentence cites.
        ungrounded: list[str] = []
        for s in sentences:
            cited = [int(n) for n in CITATION.findall(s) if int(n) in valid]
            if not cited:
                continue
            pool = " ".join(sources[n - 1]["text"] + " " + sources[n - 1].get("date", "") for n in cited)
            for num in NUMBER.findall(CITATION.sub("", s)):
                if num not in pool:
                    ungrounded.append(num)
        if ungrounded:
            events.append(GuardEvent("output", "ungrounded_number", "flagged", ",".join(sorted(set(ungrounded)))))
        return OutputCheck(answer, events, unsupported_sentences=len(unsupported), ungrounded_numbers=ungrounded)
