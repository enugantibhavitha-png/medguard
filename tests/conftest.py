import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("OPENAI_API_KEY", "")  # tests always run offline

from medguard.assistant import MedGuard  # noqa: E402
from medguard.audit import AuditLog  # noqa: E402


@pytest.fixture(scope="session")
def mg():
    return MedGuard(audit=AuditLog(Path(tempfile.mkdtemp()) / "audit.jsonl"))


@pytest.fixture(scope="session")
def patient(mg):
    return next(d["patient"] for d in mg.index.docs if d["doc_type"] == "medications" and "ACTIVE" in d["text"])


@pytest.fixture(scope="session")
def real(mg, patient):
    """Raw identity of the selected test patient (from the vault source, test-only)."""
    from medguard.phi import pseudo_id
    pid = next(k for k in mg.deid.mpi if pseudo_id(k) == patient)
    return pid, mg.deid.mpi[pid]
