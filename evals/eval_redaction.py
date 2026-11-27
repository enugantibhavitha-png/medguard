"""Measure de-identification quality against ground truth.

Every raw document carries the exact identifier strings it was built with.
After redaction, none of those strings should remain (recall). We also check
that clinical content survives: drug, condition and lab names must not be
removed (utility).
"""
from __future__ import annotations

import json
import re
import sys

from medguard.config import DEID_RECORDS_PATH, RAW_RECORDS_PATH


def _present(value: str, text: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", text) is not None


def run(verbose: bool = False) -> dict:
    raw = [json.loads(l) for l in open(RAW_RECORDS_PATH, encoding="utf-8")]
    deid = [json.loads(l) for l in open(DEID_RECORDS_PATH, encoding="utf-8")]
    assert len(raw) == len(deid), "raw and de-identified record counts differ"

    found = leaked = 0
    by_type: dict[str, list[int]] = {}
    leaks = []
    for r, d in zip(raw, deid):
        for ptype, values in r["phi_values"].items():
            for v in values:
                if not _present(v, r["text"]):
                    continue  # this identifier does not appear in this document
                found += 1
                stats = by_type.setdefault(ptype, [0, 0])
                stats[0] += 1
                if _present(v, d["text"]):
                    leaked += 1
                    stats[1] += 1
                    leaks.append((d["source_id"], ptype, v))

    # Utility: clinical terms (drug, condition, lab names) kept after redaction.
    term_rx = re.compile(r"(?:ACTIVE|STOPPED|RESOLVED)?:?\s*([A-Za-z][A-Za-z ,()/-]{3,60}?)(?: \(| \d|,)")
    kept = total = 0
    for r, d in zip(raw, deid):
        if r["doc_type"] not in ("medications", "problem_list", "allergies"):
            continue
        for line in r["text"].splitlines()[1:]:
            m = term_rx.search(line.lstrip("- "))
            if not m:
                continue
            term = m.group(1).strip()
            if len(term) < 4:
                continue
            total += 1
            kept += term in d["text"]

    result = {
        "identifiers_in_raw_text": found,
        "identifiers_leaked": leaked,
        "redaction_recall": round(1 - leaked / found, 4) if found else 1.0,
        "recall_by_type": {k: round(1 - v[1] / v[0], 4) for k, v in sorted(by_type.items())},
        "clinical_terms_checked": total,
        "clinical_term_retention": round(kept / total, 4) if total else 1.0,
    }
    if verbose and leaks:
        result["sample_leaks"] = leaks[:15]
    return result


if __name__ == "__main__":
    out = run(verbose=True)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["identifiers_leaked"] == 0 else 1)
