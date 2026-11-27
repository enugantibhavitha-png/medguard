from datetime import date

from medguard.phi import date_offset, pseudo_id


def test_structured_identifiers_removed(mg):
    text = "SSN: 999-12-3456. Call (555) 012-3456 or jane.doe@example.com. MRN: 12345678. 12 Oak Street, Boston, MA 02118"
    out = mg.deid.redact(text).text
    for raw in ("999-12-3456", "(555) 012-3456", "jane.doe@example.com", "12345678", "12 Oak Street", "02118"):
        assert raw not in out
    assert "[SSN]" in out and "[PHONE]" in out and "[EMAIL]" in out and "[MRN]" in out


def test_patient_name_becomes_patient_token(mg, real):
    pid, p = real
    out = mg.deid.redact(f"{p['first']} {p['last']} was seen today.", pid).text
    assert p["first"] not in out and p["last"] not in out
    assert out.startswith("[PATIENT]")


def test_unknown_name_caught_by_ner(mg):
    out = mg.deid.redact("Her daughter Margaret Holloway drove her to the visit.").text
    assert "Margaret Holloway" not in out


def test_drug_and_condition_names_survive(mg):
    text = "ACTIVE: Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet for Acute bronchitis (disorder)"
    assert mg.deid.redact(text).text == text


def test_date_shift_is_consistent_and_keeps_intervals(mg, real):
    pid, _ = real
    a = mg.deid.redact("Admitted 2024-03-01, discharged 2024-03-11.", pid).text
    import re
    d1, d2 = [date.fromisoformat(x) for x in re.findall(r"\d{4}-\d{2}-\d{2}", a)]
    assert (d2 - d1).days == 10
    assert (date(2024, 3, 1) - d1).days == date_offset(pid)


def test_year_mode_keeps_only_year(mg, real):
    from medguard.phi import Deidentifier
    d = Deidentifier(mpi=mg.deid.mpi, date_mode="year")
    assert d.redact("Seen 2024-03-01", real[0]).text == "Seen 2024"


def test_age_over_89_is_aggregated(mg):
    assert "age 90+" in mg.deid.redact("DOB on file (age 94)").text


def test_pseudo_id_is_stable_and_opaque(real):
    pid, _ = real
    assert pseudo_id(pid) == pseudo_id(pid)
    assert pid[:8].upper() not in pseudo_id(pid)


def test_free_text_note_keeps_drug_and_removes_people(mg):
    note = ("Wife Linda Carter can be reached at (555) 014-2290. Started Aspirin 81 MG Oral Tablet. "
            "Follow-up with Dr. Alvarez.")
    out = mg.deid.redact(note).text
    assert "Linda Carter" not in out and "Alvarez" not in out
    assert "Aspirin 81 MG Oral Tablet" in out
