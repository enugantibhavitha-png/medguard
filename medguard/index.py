"""Retrieval over de-identified records, always scoped to one patient.

Patient scoping is enforced here, not left to the prompt: a query can only ever
retrieve documents for the patient the user selected (HIPAA "minimum
necessary"). Ranking is BM25, with optional embedding search fused in when an
OpenAI key is configured.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from medguard.config import DEID_RECORDS_PATH

_STOP = set("""a an and are as at be by for from has have in is it of on or the to was were with
what which who whom when where how does do did this that patient patients any all their her his
its record records chart show tell me list please""".split())

# Words that point at a document type, used as a light boost.
_TYPE_HINTS = {
    "medications": {"medication", "medications", "meds", "currently", "taking", "dose", "doses", "drug", "drugs", "prescription", "prescribed", "taking", "rx"},
    "problem_list": {"condition", "conditions", "diagnosis", "diagnoses", "problem", "problems", "history", "disorder"},
    "allergies": {"allergy", "allergies", "allergic", "reaction", "reactions"},
    "immunizations": {"vaccine", "vaccines", "vaccination", "immunization", "immunizations", "shot", "shots"},
    "care_plans": {"care", "plan", "plans", "careplan"},
    "labs_vitals": {"lab", "labs", "vital", "vitals", "bmi", "blood", "pressure", "weight", "height",
                    "cholesterol", "glucose", "a1c", "hemoglobin", "result", "results", "latest"},
    "encounter_note": {"visit", "visits", "encounter", "encounters", "seen", "admission", "emergency", "last", "recent"},
}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in toks if t not in _STOP]


@dataclass
class Hit:
    doc: dict
    score: float


class PatientIndex:
    def __init__(self, path=DEID_RECORDS_PATH, k1: float = 1.4, b: float = 0.75):
        self.docs = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.by_patient: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.docs):
            self.by_patient[d["patient"]].append(i)
        self.tf = [Counter(tokenize(d["doc_type"].replace("_", " ") + " " + d["text"])) for d in self.docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def patients(self) -> list[str]:
        return sorted(self.by_patient)

    def search(self, query: str, patient: str, k: int = 5) -> list[Hit]:
        if patient not in self.by_patient:
            raise KeyError(f"Unknown patient {patient}")
        q = tokenize(query)
        qset = set(q)
        hits = []
        for i in self.by_patient[patient]:
            tf, dl = self.tf[i], self.len[i]
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    score += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            hint = _TYPE_HINTS.get(self.docs[i]["doc_type"], set())
            if qset & hint:
                score += 8.0  # the question names this kind of document
            hits.append(Hit(self.docs[i], score))
        hits.sort(key=lambda h: (h.score, h.doc["date"]), reverse=True)
        return [h for h in hits[:k] if h.score > 0] or hits[:min(k, 2)]
