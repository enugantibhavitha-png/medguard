"""Central configuration. Everything sensitive comes from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_RECORDS_PATH = DATA_DIR / "records_raw.jsonl"          # synthetic, contains fake PHI
DEID_RECORDS_PATH = DATA_DIR / "records_deid.jsonl"        # de-identified, what the assistant sees
MPI_PATH = DATA_DIR / "mpi.json"                           # master patient index (identity vault source)
DIRECTORY_PATH = DATA_DIR / "directory.json"               # provider and facility names
PROMPTS_DIR = ROOT / "prompts"
AUDIT_LOG_PATH = Path(os.getenv("MEDGUARD_AUDIT_LOG", ROOT / "logs" / "audit.jsonl"))

# Secret used to derive pseudonymous patient IDs and per-patient date shifts.
# In production this lives in a secrets manager, never in code.
DEID_SECRET = os.getenv("MEDGUARD_DEID_SECRET", "local-dev-secret-change-me")

# "shift": shift every date by a secret per-patient offset (keeps intervals).
# "year":  HIPAA Safe Harbor style, keep only the year.
DATE_MODE = os.getenv("MEDGUARD_DATE_MODE", "shift")

# LLM settings. With no API key the assistant runs in extractive mode (no LLM call).
LLM_MODEL = os.getenv("MEDGUARD_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TOP_K = int(os.getenv("MEDGUARD_TOP_K", "5"))
