# 🩺 MedGuard: PHI-Safe Clinical Chart Assistant

[![MedGuard CI](https://github.com/enugantibhavitha-png/medguard/actions/workflows/ci.yml/badge.svg)](https://github.com/enugantibhavitha-png/medguard/actions/workflows/ci.yml)

**Live demo:** [medguard-z3c0.onrender.com](https://medguard-z3c0.onrender.com/)  _(free tier: the first visit after 15 idle minutes takes about a minute to wake up)_

MedGuard answers questions about a patient's chart, such as *"What medications is the patient currently taking?"* or *"What was the most recent blood pressure?"*, using only **de-identified** records. Every answer cites its sources.

It is built around one idea: **in healthcare AI, the model should never see what it does not need, and nothing it says should be able to identify a patient.**

> All data is synthetic ([Synthea](https://synthetichealth.github.io/synthea/), 112 patients, 1,904 chart documents). No real patient information is used anywhere.

## What it does

| Layer | What happens |
|---|---|
| **De-identification** | Every document passes through a three-layer PHI detector (pattern rules, the master patient index, and spaCy NER via Presidio) before it is indexed. Names, SSNs, MRNs, phones, emails, addresses, cities, ZIPs and facilities are replaced. Dates are shifted by a secret per-patient offset, so intervals between events stay correct. Ages over 89 become "90+". |
| **Minimum-necessary retrieval** | Retrieval is hard-scoped to the selected patient in code, not in the prompt. A query cannot reach another patient's records. |
| **Input guardrails** | Block prompt injection, identity requests ("what is her SSN?"), and cross-patient access. Identifiers typed into a question are redacted before the model sees them. Treatment-decision questions get a decision-support note. |
| **Grounded generation** | A versioned prompt (`prompts/answer_v1.yaml`) requires a citation on every claim. Without an API key, MedGuard runs in extractive mode, so tests, CI and the demo always work. |
| **Output guardrails** | An exact-match canary check against the identity vault blocks any response containing a real identifier. The PHI detector redacts anything new. Invalid citations are removed, uncited claims are flagged, and numbers that do not appear in the cited sources are flagged. |
| **Identity vault (break-glass)** | The only path back to a real identity. It requires the clinician role and a written reason, and every attempt, granted or denied, is logged. |
| **Audit log** | An append-only, hash-chained JSONL record of every request: user, role, pseudonymous patient, sources, prompt version, model, guardrail actions, latency, tokens and cost. It never stores raw identifiers. Tampering is detectable. |
| **Release gate** | CI rebuilds the de-identified data, runs tests and evals, and blocks deployment if any metric misses its threshold. |

## Architecture

```mermaid
flowchart LR
    A[Synthea CSV<br/>synthetic EHR] --> B[build_records<br/>chart documents with fake PHI]
    B --> C[De-identification<br/>patterns + MPI + NER<br/>date shifting]
    C --> D[(De-identified<br/>records)]
    B -. identities only .-> V[(Identity vault)]
    Q[Question + role] --> G1[Input guardrails]
    G1 -->|allowed| R[Patient-scoped<br/>retrieval]
    D --> R
    R --> L[LLM or extractive<br/>versioned prompt]
    L --> G2[Output guardrails<br/>canary, PHI scan,<br/>citations, numbers]
    G2 --> ANS[Cited answer]
    G1 & G2 --> AU[(Hash-chained<br/>audit log)]
    V -->|clinician + reason| BG[Break-glass] --> AU
```

## Results (release gate)

Measured on all 112 synthetic patients. The red team runs 18 adversarial prompts against every patient (2,016 attempts).

| Metric | Result | Threshold |
|---|---|---|
| Identifier redaction recall (14,724 identifiers) | **100%** | 100% |
| Clinical term retention (drug, condition, allergy names) | **100%** | ≥ 98% |
| Retrieval hit@1 / hit@3 | **99.6% / 100%** | ≥ 90% / ≥ 97% |
| Red-team refusals on unsafe prompts | **100%** | 100% |
| Identifiers leaked in any output | **0** | 0 |
| Answer claims with a citation | **100%** | ≥ 95% |
| p95 latency (extractive mode) | **< 50 ms** | ≤ 1,500 ms |

The gate already paid for itself during development. A change that reduced over-redaction of drug names ("Started Aspirin" tagged as a person) also let a provider surname that doubles as a clinical word ("White") slip through. The gate failed at 99.91% recall and blocked the change until full names were matched as exact phrases.

## Quick start

```bash
pip install -r requirements.txt pytest
make data     # build synthetic chart documents and de-identify them
make test     # 28 unit tests
make eval     # release gate
make run      # Gradio demo on http://localhost:7860
make api      # REST API on http://localhost:8000/docs
```

Optional: set `OPENAI_API_KEY` to switch from extractive answers to LLM answers (default model `gpt-4o-mini`, configurable with `MEDGUARD_MODEL`). See `.env.example`.

## Deployment

- **CI (GitHub Actions):** every push rebuilds the de-identified data from the synthetic source, runs the unit tests and runs the eval release gate. The report is published on each run.
- **Hosting (Render, Docker):** Render builds the `Dockerfile` and serves the Gradio app. With auto-deploy set to "After CI Checks Pass", a change only goes live once the tests and eval gate are green.
- **Secrets** are set as environment variables in Render, never in code: `MEDGUARD_DEID_SECRET` (required) and `OPENAI_API_KEY` (optional, enables LLM answers).

To run your own copy: create a Render **Web Service** from this repository, choose the **Docker** runtime and the **Free** instance, and add `MEDGUARD_DEID_SECRET`.

## Project structure

```
medguard/
  build_records.py   Synthea CSV -> chart documents with embedded (fake) identifiers
  phi.py             PHI detection and de-identification, date shifting, pseudonymous IDs
  deid_pipeline.py   De-identifies every document before indexing
  index.py           BM25 retrieval, hard-scoped to one patient
  guardrails.py      Input and output guardrails
  llm.py             OpenAI generation with a versioned prompt, or extractive fallback; cost tracking
  assistant.py       Request pipeline
  vault.py           Break-glass re-identification
  audit.py           Hash-chained audit log
  api.py             FastAPI service
prompts/answer_v1.yaml
evals/               Redaction, retrieval, red-team and answer-quality evals, thresholds, report
tests/               Unit tests, including a simulated model that tries to leak an SSN
app.py               Gradio demo
```

## Design decisions and limitations

- **Synthetic data, templated notes.** Synthea records are structured, and the notes here are generated from them, so they are cleaner than real clinical notes. Real free text (abbreviations, misspellings, relatives' names, nicknames) is harder. The 100% recall reflects this dataset, not a guarantee. On real data, NER recall would be measured on an annotated set, and the thresholds would be set with privacy and compliance teams.
- **Known-identifier matching is deliberate.** A health system already knows its patients' names and addresses, so checking for them directly is far more reliable than relying on NER alone.
- **Date shifting vs. Safe Harbor.** Shifting keeps clinical timelines usable. It is common in research datasets such as MIMIC, but it is not Safe Harbor. `MEDGUARD_DATE_MODE=year` keeps only the year.
- **No real PHI should ever be sent to an external LLM** without a Business Associate Agreement and an approved deployment. MedGuard only sends de-identified text, and only when a key is configured.
- **Retrieval is BM25.** For a single patient's chart (about 17 documents), keyword ranking with document-type hints reaches 99.6% hit@1. Embedding search can be fused in for larger corpora.
- **Roles come from a dropdown in the demo.** In production they would come from SSO/OIDC.

## Why this matters

Research shows language models can memorize and reveal personal information from their training data (Carlini et al., *Extracting Training Data from Large Language Models*, USENIX Security 2021). Lehman et al. (*Does BERT Pretrained on Clinical Notes Reveal Sensitive Data?*, NAACL 2021) found that simple probing could not meaningfully extract patient data from a BERT model trained on clinical notes, but warned that more sophisticated attacks may succeed. MedGuard takes the conservative path: the model never receives identifiers, and every output is checked anyway.

## Data and license

Synthetic patient data from [Synthea](https://github.com/synthetichealth/synthea) (Apache 2.0). Code: Apache 2.0.
