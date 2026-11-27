"""Identity vault: the only path from a pseudonymous ID back to a real patient.

Re-identification is never done by the model. It requires the clinician role
and a written reason ("break-glass"), and every attempt, allowed or denied,
goes to the audit log.
"""
from __future__ import annotations

from medguard.audit import AuditLog
from medguard.phi import pseudo_id

ROLES_ALLOWED = {"clinician"}


class AccessDenied(PermissionError):
    pass


class IdentityVault:
    def __init__(self, mpi: dict[str, dict], audit: AuditLog):
        self._by_pseudo = {pseudo_id(pid): p for pid, p in mpi.items()}
        self.audit = audit

    def reidentify(self, patient: str, user: str, role: str, reason: str) -> dict:
        allowed = role in ROLES_ALLOWED and len(reason.strip()) >= 15 and patient in self._by_pseudo
        self.audit.write({
            "event": "reidentification", "user": user, "role": role, "patient": patient,
            "reason": reason.strip()[:200], "decision": "granted" if allowed else "denied",
        })
        if not allowed:
            if role not in ROLES_ALLOWED:
                raise AccessDenied(f"Role '{role}' is not permitted to re-identify patients.")
            if len(reason.strip()) < 15:
                raise AccessDenied("A clinical reason of at least 15 characters is required.")
            raise AccessDenied("Unknown patient.")
        p = self._by_pseudo[patient]
        # Minimum necessary: identity fields for verification only, not the full registration record.
        return {"name": f"{p['first']} {p['last']}", "mrn": p["mrn"], "dob": p["dob"]}
