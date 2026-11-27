"""De-identify every raw chart document before anything downstream can see it.

Only the output of this step (records_deid.jsonl) is indexed and sent to the
model. Raw records stay behind the identity vault.

Usage:
    python -m medguard.deid_pipeline
"""
from __future__ import annotations

import json
import time

from medguard.config import DEID_RECORDS_PATH, RAW_RECORDS_PATH
from medguard.phi import Deidentifier, date_offset, pseudo_id


def run() -> dict:
    deid = Deidentifier()
    t0 = time.time()
    totals: dict[str, int] = {}
    n = 0
    with open(RAW_RECORDS_PATH, encoding="utf-8") as src, open(DEID_RECORDS_PATH, "w", encoding="utf-8") as dst:
        for line in src:
            doc = json.loads(line)
            pid = doc["patient_id"]
            res = deid.redact(doc["text"], pid)
            for k, v in res.counts().items():
                totals[k] = totals.get(k, 0) + v
            shifted = deid.redact(doc["date"], pid, use_ner=False).text if doc["date"] else ""
            dst.write(json.dumps({
                "doc_id": doc["doc_id"].split("-", 1)[1].replace(doc["patient_id"][:8], ""),
                "source_id": f"{pseudo_id(pid)}:{doc['doc_type']}:{doc['doc_id'].rsplit('-', 1)[1]}",
                "patient": pseudo_id(pid),
                "doc_type": doc["doc_type"],
                "date": shifted,
                "text": res.text,
                "redactions": res.counts(),
            }) + "\n")
            n += 1
    stats = {"documents": n, "seconds": round(time.time() - t0, 1), "redactions_by_type": totals}
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    run()
