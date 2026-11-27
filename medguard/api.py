"""REST API for integrating MedGuard into other applications.

    uvicorn medguard.api:app --port 8000

Caller identity and role come from headers here for simplicity. In a real
deployment they would come from the organization's identity provider (SSO/OIDC).
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from medguard.assistant import MedGuard
from medguard.vault import AccessDenied

app = FastAPI(title="MedGuard", version="1.0.0",
              description="PHI-safe clinical chart assistant over de-identified synthetic records.")
mg = MedGuard()


class AskRequest(BaseModel):
    patient: str = Field(..., examples=["PT-A3B352C8"])
    question: str = Field(..., min_length=3, max_length=1000)


class ReidentifyRequest(BaseModel):
    patient: str
    reason: str = Field(..., min_length=15)


@app.get("/health")
def health() -> dict:
    ok, n = mg.audit.verify()
    return {"status": "ok", "patients": len(mg.index.patients()), "audit_chain_valid": ok, "audit_entries": n}


@app.get("/patients")
def patients() -> list[dict]:
    return mg.patients()


@app.post("/ask")
def ask(req: AskRequest, x_user: str = Header("api-user"), x_role: str = Header("analyst")) -> dict:
    if req.patient not in mg.index.by_patient:
        raise HTTPException(404, "Unknown patient")
    return asdict(mg.ask(req.question, req.patient, user=x_user, role=x_role))


@app.post("/reidentify")
def reidentify(req: ReidentifyRequest, x_user: str = Header("api-user"), x_role: str = Header("analyst")) -> dict:
    try:
        return mg.vault.reidentify(req.patient, x_user, x_role, req.reason)
    except AccessDenied as e:
        raise HTTPException(403, str(e)) from e


@app.get("/audit")
def audit(limit: int = 50, x_role: str = Header("analyst")) -> list[dict]:
    if x_role not in ("auditor", "clinician"):
        raise HTTPException(403, "Audit log access requires the auditor role.")
    return mg.audit.read(limit)
