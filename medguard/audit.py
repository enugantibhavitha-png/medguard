"""Append-only, hash-chained audit log.

Every request is logged: who asked, in what role, about which (pseudonymous)
patient, which sources were used, which prompt and model produced the answer,
what the guardrails did, latency and cost. No raw identifiers are written.
Each entry stores the hash of the previous one, so edits or deletions are
detectable with ``verify()``.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from medguard.config import AUDIT_LOG_PATH

_LOCK = threading.Lock()
GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: Path = AUDIT_LOG_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS
        with open(self.path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            last = f.read().splitlines()[-1]
        return json.loads(last)["hash"]

    def write(self, event: dict) -> str:
        with _LOCK:
            entry = {
                "audit_id": uuid.uuid4().hex[:12],
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **event,
                "prev_hash": self._last_hash(),
            }
            entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            return entry["audit_id"]

    def read(self, limit: int = 100) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(l) for l in lines[-limit:]]

    def verify(self) -> tuple[bool, int]:
        """Recompute the hash chain. Returns (ok, entries_checked)."""
        prev = GENESIS
        n = 0
        if not self.path.exists():
            return True, 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            h = e.pop("hash")
            if e["prev_hash"] != prev or hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest() != h:
                return False, n
            prev, n = h, n + 1
        return True, n
