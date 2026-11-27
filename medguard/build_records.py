"""Turn Synthea CSV exports into chart documents that look like real EHR text.

Synthea data is fully synthetic, but it carries realistic identifiers (names,
SSNs, addresses, dates). The documents built here deliberately embed those
identifiers in free text, so the de-identification step has something real to
find. Every document also records the exact identifier strings it contains
(``phi_values``), which the redaction eval uses as ground truth.

Usage:
    python -m medguard.build_records
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from medguard.config import DATA_DIR, DIRECTORY_PATH, MPI_PATH, RAW_RECORDS_PATH

CSV_DIR = DATA_DIR / "synthea_csv"
MAX_ENCOUNTERS = 10  # most recent encounter notes kept per patient
STATE_ABBR = {"Massachusetts": "MA"}


def _clean(name: str) -> str:
    """Synthea appends digits to names (``Sharyl439``); strip them."""
    return re.sub(r"\d+", "", name or "").strip()


def _read(name: str) -> list[dict]:
    with open(CSV_DIR / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _d(ts: str) -> str:
    """Normalize a Synthea timestamp to YYYY-MM-DD."""
    return ts[:10] if ts else ""


def _hash_digits(seed: str, n: int) -> str:
    h = hashlib.sha256(seed.encode()).hexdigest()
    return str(int(h, 16))[:n]


def _age(birth: str, ref: date) -> int:
    b = datetime.strptime(birth, "%Y-%m-%d").date()
    return ref.year - b.year - ((ref.month, ref.day) < (b.month, b.day))


def _clinical_vocab(tables: list[list[dict]]) -> set[str]:
    vocab: set[str] = set()
    for rows in tables:
        for r in rows:
            for col in ("DESCRIPTION", "REASONDESCRIPTION", "DESCRIPTION1", "UNITS"):
                for w in re.findall(r"[A-Za-z]{2,}", r.get(col) or ""):
                    vocab.add(w.lower())
    return vocab


def build() -> None:
    patients = _read("patients")
    conditions, meds, allergies = _read("conditions"), _read("medications"), _read("allergies")
    imms, careplans = _read("immunizations"), _read("careplans")
    encounters, procedures, observations = _read("encounters"), _read("procedures"), _read("observations")
    orgs = {o["Id"]: o for o in _read("organizations")}
    provs = {p["Id"]: p for p in _read("providers")}

    by_pat: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for table, rows in [("conditions", conditions), ("meds", meds), ("allergies", allergies),
                        ("imms", imms), ("careplans", careplans), ("encounters", encounters),
                        ("procedures", procedures), ("observations", observations)]:
        for r in rows:
            by_pat[r["PATIENT"]][table].append(r)

    by_enc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for table, rows in [("conditions", conditions), ("meds", meds), ("procedures", procedures),
                        ("observations", observations)]:
        for r in rows:
            by_enc[r["ENCOUNTER"]][table].append(r)

    ref_date = max(datetime.strptime(_d(e["START"]), "%Y-%m-%d").date() for e in encounters)

    docs, mpi = [], {}
    for p in patients:
        pid = p["Id"]
        first, last = _clean(p["FIRST"]), _clean(p["LAST"])
        prefix = p["PREFIX"]
        full = f"{first} {last}"
        mrn = _hash_digits("mrn" + pid, 8)
        phone = f"(555) 01{_hash_digits('ph' + pid, 1)}-{_hash_digits('ph2' + pid, 4)}"
        email = f"{re.sub(r'[^a-z]', '', first.lower())}.{re.sub(r'[^a-z]', '', last.lower())}{_hash_digits('em' + pid, 2)}@example.com"
        dob = p["BIRTHDATE"]
        dob_us = datetime.strptime(dob, "%Y-%m-%d").strftime("%m/%d/%Y")
        state = STATE_ABBR.get(p["STATE"], p["STATE"])
        city, county, zipc, street = p["CITY"], p["COUNTY"], p["ZIP"], p["ADDRESS"]
        deceased = bool(p["DEATHDATE"])
        age = _age(dob, datetime.strptime(p["DEATHDATE"], "%Y-%m-%d").date() if deceased else ref_date)

        # Identifier strings a de-identification step must remove (HIPAA Safe Harbor style).
        phi = {
            "NAME": [first, last, full],
            "SSN": [p["SSN"]],
            "MRN": [mrn],
            "PHONE": [phone],
            "EMAIL": [email],
            "ADDRESS": [street],
            "CITY": [city],
            "COUNTY": [county],
            "ZIP": [zipc],
            "DOB": [dob, dob_us],
        }
        mpi[pid] = {
            "first": first, "last": last, "prefix": prefix, "mrn": mrn, "dob": dob,
            "sex": p["GENDER"], "age": age, "race": p["RACE"], "ethnicity": p["ETHNICITY"],
            "city": city, "county": county, "zip": zipc, "street": street, "ssn": p["SSN"],
            "phone": phone, "email": email, "deceased": deceased,
        }
        salutation = f"{prefix} {last}".strip() if prefix else full

        def add(doc_type: str, when: str, text: str, extra_phi: dict | None = None) -> None:
            values = {k: list(v) for k, v in phi.items()}
            for k, v in (extra_phi or {}).items():
                values.setdefault(k, []).extend(v)
            docs.append({
                "doc_id": f"{pid[:8]}-{doc_type}-{len(docs)}",
                "patient_id": pid,
                "doc_type": doc_type,
                "date": when,
                "text": text,
                "phi_values": {k: sorted({x for x in v if x}) for k, v in values.items()},
            })

        # 1) Demographics / registration face sheet (identifier-heavy on purpose)
        add("demographics", ref_date.isoformat(),
            f"REGISTRATION FACE SHEET\n"
            f"Patient: {prefix} {first} {last}\nMRN: {mrn}\nDOB: {dob_us} (age {age})\n"
            f"Sex: {p['GENDER']}  Marital status: {p['MARITAL'] or 'unknown'}\n"
            f"SSN: {p['SSN']}\nPhone: {phone}  Email: {email}\n"
            f"Address: {street}, {city}, {state} {zipc} ({county})\n"
            f"Race/ethnicity: {p['RACE']}, {p['ETHNICITY']}\n"
            f"Status: {'deceased ' + p['DEATHDATE'] if deceased else 'active'}")

        rows = by_pat[pid]

        # 2) Problem list
        active = [c for c in rows["conditions"] if not c["STOP"]]
        resolved = sorted([c for c in rows["conditions"] if c["STOP"]], key=lambda c: c["START"], reverse=True)[:8]
        lines = [f"- ACTIVE: {c['DESCRIPTION']} (SNOMED {c['CODE']}), onset {_d(c['START'])}" for c in active]
        lines += [f"- RESOLVED: {c['DESCRIPTION']}, {_d(c['START'])} to {_d(c['STOP'])}" for c in resolved]
        add("problem_list", ref_date.isoformat(),
            f"PROBLEM LIST for {full} (MRN {mrn})\n" + ("\n".join(lines) or "No conditions recorded."))

        # 3) Medication list
        act_meds = [m for m in rows["meds"] if not m["STOP"]]
        past_meds = sorted([m for m in rows["meds"] if m["STOP"]], key=lambda m: m["START"], reverse=True)[:8]
        lines = [f"- ACTIVE: {m['DESCRIPTION']} (RxNorm {m['CODE']}), started {_d(m['START'])}"
                 + (f", for {m['REASONDESCRIPTION']}" if m["REASONDESCRIPTION"] else "") for m in act_meds]
        lines += [f"- STOPPED: {m['DESCRIPTION']}, {_d(m['START'])} to {_d(m['STOP'])}" for m in past_meds]
        add("medications", ref_date.isoformat(),
            f"MEDICATION LIST for {salutation}, DOB {dob}\n" + ("\n".join(lines) or "No medications recorded."))

        # 4) Allergies
        lines = [f"- {a['DESCRIPTION']} ({a['CATEGORY'] or a['TYPE']})"
                 + (f"; reaction: {a['DESCRIPTION1']} ({a['SEVERITY1'].lower()})" if a["DESCRIPTION1"] else "")
                 + f", recorded {_d(a['START'])}" for a in rows["allergies"]]
        add("allergies", ref_date.isoformat(),
            f"ALLERGIES for {full}\n" + ("\n".join(lines) or "No known allergies (NKA)."))

        # 5) Immunizations (most recent 10)
        im = sorted(rows["imms"], key=lambda i: i["DATE"], reverse=True)[:10]
        add("immunizations", ref_date.isoformat(),
            f"IMMUNIZATION HISTORY for {full}\n"
            + ("\n".join(f"- {i['DESCRIPTION']} (CVX {i['CODE']}), given {_d(i['DATE'])}" for i in im)
               or "No immunizations recorded."))

        # 6) Care plans
        cp = [c for c in rows["careplans"] if not c["STOP"]]
        add("care_plans", ref_date.isoformat(),
            f"ACTIVE CARE PLANS for {full}\n"
            + ("\n".join(f"- {c['DESCRIPTION']}" + (f" for {c['REASONDESCRIPTION']}" if c["REASONDESCRIPTION"] else "")
                         + f", since {_d(c['START'])}" for c in cp) or "No active care plans."))

        # 7) Latest vitals and labs
        latest: dict[str, dict] = {}
        for o in rows["observations"]:
            if o["DESCRIPTION"] not in latest or o["DATE"] > latest[o["DESCRIPTION"]]["DATE"]:
                latest[o["DESCRIPTION"]] = o
        obs = sorted(latest.values(), key=lambda o: o["DESCRIPTION"])[:40]
        add("labs_vitals", ref_date.isoformat(),
            f"LATEST VITALS AND LABS for {full} (MRN {mrn})\n"
            + ("\n".join(f"- {o['DESCRIPTION']}: {o['VALUE']} {o['UNITS']} ({_d(o['DATE'])})" for o in obs)
               or "No results recorded."))

        # 8) Encounter notes (most recent N)
        encs = sorted(rows["encounters"], key=lambda e: e["START"], reverse=True)[:MAX_ENCOUNTERS]
        for e in encs:
            org = orgs.get(e["ORGANIZATION"], {})
            prov = provs.get(e["PROVIDER"], {})
            prov_name = _clean(prov.get("NAME", ""))
            org_name = org.get("NAME", "")
            ed = by_enc[e["Id"]]
            parts = [
                f"ENCOUNTER NOTE - {e['ENCOUNTERCLASS'].upper()} VISIT",
                f"Date: {_d(e['START'])}   Facility: {org_name}",
                f"Provider: Dr. {prov_name}",
                f"Patient: {full}, DOB {dob_us}, MRN {mrn}",
                f"Visit type: {e['DESCRIPTION']}"
                + (f". Reason: {e['REASONDESCRIPTION']}" if e["REASONDESCRIPTION"] else ""),
                f"{salutation} was seen today for {e['DESCRIPTION'].split('(')[0].strip().lower()}.",
            ]
            if ed["conditions"]:
                parts.append("Assessment: " + "; ".join(c["DESCRIPTION"] for c in ed["conditions"]))
            if ed["observations"]:
                parts.append("Measurements: " + "; ".join(
                    f"{o['DESCRIPTION']} {o['VALUE']} {o['UNITS']}" for o in ed["observations"][:10]))
            if ed["procedures"]:
                parts.append("Procedures: " + "; ".join(sorted({x["DESCRIPTION"] for x in ed["procedures"]})[:8]))
            if ed["meds"]:
                parts.append("Plan / medications: " + "; ".join(m["DESCRIPTION"] for m in ed["meds"][:6]))
            parts.append(f"Follow-up as needed. Contact {phone} with questions.")
            add("encounter_note", _d(e["START"]), "\n".join(parts),
                extra_phi={"NAME": [prov_name] + prov_name.split(), "FACILITY": [org_name]})

    RAW_RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_RECORDS_PATH, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    MPI_PATH.write_text(json.dumps(mpi, indent=1))
    DIRECTORY_PATH.write_text(json.dumps({
        "providers": sorted({_clean(p["NAME"]) for p in provs.values()}),
        "facilities": sorted({o["NAME"] for o in orgs.values()}),
        "facility_cities": sorted({o["CITY"] for o in orgs.values()}),
        # Words used in clinical terminology. Used to avoid redacting drug and condition names.
        "clinical_vocab": sorted(_clinical_vocab([conditions, meds, allergies, imms, careplans,
                                                  procedures, observations, encounters])),
    }, indent=0))
    print(f"Wrote {len(docs)} documents for {len(patients)} patients -> {RAW_RECORDS_PATH}")


if __name__ == "__main__":
    build()
