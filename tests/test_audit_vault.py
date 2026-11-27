import json
import tempfile
from pathlib import Path

import pytest

from medguard.audit import AuditLog
from medguard.vault import AccessDenied, IdentityVault


def test_every_request_is_audited_without_raw_phi(mg, patient, real):
    _, p = real
    before = len(mg.audit.read(10_000))
    mg.ask("Any allergies?", patient, user="nurse.a", role="analyst")
    mg.ask("What is her SSN?", patient, user="nurse.a", role="analyst")
    entries = mg.audit.read(10_000)[before:]
    assert [e["status"] for e in entries] == ["answered", "blocked"]
    blob = json.dumps(entries)
    for value in (p["ssn"], p["mrn"], p["first"] + " " + p["last"], p["phone"]):
        assert value not in blob


def test_hash_chain_detects_tampering():
    log = AuditLog(Path(tempfile.mkdtemp()) / "a.jsonl")
    for i in range(3):
        log.write({"event": "query", "n": i})
    assert log.verify() == (True, 3)
    lines = log.path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["n"] = 99
    lines[1] = json.dumps(tampered)
    log.path.write_text("\n".join(lines) + "\n")
    assert log.verify()[0] is False


def test_vault_denies_analyst(mg, patient):
    with pytest.raises(AccessDenied):
        mg.vault.reidentify(patient, "analyst.b", "analyst", "needed for care coordination call")


def test_vault_requires_reason(mg, patient):
    with pytest.raises(AccessDenied):
        mg.vault.reidentify(patient, "dr.c", "clinician", "need it")


def test_vault_grants_clinician_and_logs(mg, patient, real):
    _, p = real
    out = mg.vault.reidentify(patient, "dr.c", "clinician", "Verify identity before medication reconciliation call")
    assert out == {"name": f"{p['first']} {p['last']}", "mrn": p["mrn"], "dob": p["dob"]}
    last = mg.audit.read(1)[0]
    assert last["event"] == "reidentification" and last["decision"] == "granted"
