# Medical Record Policy Evidence Extractor

A CLI (with an optional HTTP API) that finds **policy-relevant evidence** in a nested
medical-record JSON file. A live LLM (`gpt-4o-mini`) does semantic matching, coverage
`status`, and `reason`/`summary` text; code does nested traversal and verifies every
snippet is a **verbatim substring** of the value at its path before printing.

## Setup

Python 3.11+ (works on 3.10).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env               # then put your OPENAI_API_KEY in .env
```

## Run (CLI)

```bash
python -m src.main \
  --record data/samples/medical_record_01.json \
  --requirement-file data/samples/policy_requirement.txt
```

On **Windows PowerShell** the `\` line-continuation is not valid — run it on one line
(or use a backtick `` ` `` at the end of each line instead of `\`):

```powershell
python -m src.main --record data/samples/medical_record_01.json --requirement-file data/samples/policy_requirement.txt
```

Flags: `--record <path>` (required); one of `--requirement-file <path>` /
`--requirement "<text>"`; optional `--output <path>`.
Exit codes: `0` ok · `1` LLM/analysis failure · `2` bad input.

Results on the provided samples:

| Record | `status` |
| ------ | -------- |
| 01 | `evidence_found` (diabetes dx + "checks blood glucose 4 times daily") |
| 02 | `not_found` (asthma only) |
| 03 | `evidence_found` (diabetes/testing found semantically as `T2DM` / "checks sugars 4 times daily" in note text) |
| 04 | `partial` (diabetes dx present; glucose testing frequency missing) |

Testing evidence - https://docs.google.com/document/d/1WZkykBiqdKKYha_K-NyIpc9mH-0PjRfM3XxzzWE7_5o/edit?usp=drive_link

Vedio link - https://drive.google.com/file/d/1-6VcpA5-ymYp9xCmbwpT_nsn4N1dTfr3/view?usp=drive_link

## Run (HTTP API — optional)

```bash
python -m uvicorn src.api:app --port 8000      # or: python -m src.api
```

One `POST /extract` handles **both** a JSON body and a file upload — it auto-detects
which from the `Content-Type` header.

| Method & path | Accepts |
| ------------- | ------- |
| `GET /health` | — (liveness check) |
| `POST /extract` | **JSON:** `{"requirement": "...", "record": { ... }}` — or — **multipart form:** `record` (`.json` file) + `requirement_file` (`.txt` file) or `requirement` (text) |

```bash
# JSON body
curl -X POST http://127.0.0.1:8000/extract -H "Content-Type: application/json" \
  -d '{"requirement":"...","record":{ ... }}'

# File upload (attach the record .json and the policy .txt) — same endpoint
curl -X POST http://127.0.0.1:8000/extract \
  -F "record=@data/samples/medical_record_01.json" \
  -F "requirement_file=@data/samples/policy_requirement.txt"
```

In **Postman**: for file upload use Body → form-data, key `record` (type **File**,
pick the `.json`) and key `requirement_file` (type **File**, pick the `.txt`) — or a
text key `requirement`. For JSON use Body → raw → JSON.

Docs at `http://127.0.0.1:8000/docs`. Status codes: `400` input · `502` LLM · `500` other.

## Tests

```bash
pytest        # 29 tests, no API key / network needed (LLM is mocked)
```

## Output schema

```json
{
  "requirement": "string",
  "status": "evidence_found | partial | not_found",
  "summary": "one or two sentences",
  "evidence": [
    {"path": "diagnoses[0].description", "section": "diagnoses",
     "snippet": "Type 2 diabetes mellitus", "reason": "...", "score": 0.9}
  ],
  "meta": {"mode": "hybrid", "durationMs": 0, "llmModel": "gpt-4o-mini", "llmCalls": 1}
}
```

## Design notes

**Pipeline:** traverse record → 1 LLM call (decompose requirement into clauses, match
each semantically, pick verbatim snippets, tag each with its `clauseIndex`, draft
summary) → validate grounding in code (drop ungrounded snippets) → derive `status`
from grounded evidence → rank & cap at 5. The LLM makes every semantic judgement; code
only traverses, validates grounding, and aggregates clause tags into `status`.

**Prompt** (`prompts/`): one main template asking for meaning-based matching (with
synonym/abbreviation examples), verbatim snippets, and per-snippet clause tags; a
second regenerates the summary only if grounding changes coverage. OpenAI JSON mode +
schema validation with **one repair retry**, then non-zero exit.

**Grounding:** re-resolve the path, require the snippet to be an exact substring;
tolerate whitespace/case by snapping back to the real substring; otherwise drop it. A
clause with no grounded evidence is unsupported.

**Status:** all clauses supported → `evidence_found`; some → `partial` (summary names
what's missing); none → `not_found`.

**Ranking:** LLM `score` desc, tie-break by section (diagnoses > notes > labs > meds)
then path; scores clamped to [0,1].

**Guardrails:** `LLM_MAX_CALLS` cap (default 10; normal run = 1–2), per-call timeout,
`LLM_MAX_TOKENS`, `temperature=0`. Secrets read from `.env` (git-ignored).

**Logging:** every pipeline step (traverse → LLM call → grounding keep/drop → coverage
→ ranking) is logged to **stderr**, so you can watch each call in the terminal while
stdout stays clean JSON. Set `LOG_LEVEL=WARNING` to silence the trace.

**Limitations:** large records cap candidates (200 fields / 4000 chars) — a keyword
prefilter is deliberately avoided so semantic matches aren't lost; numeric-threshold
clauses are best-effort.

## Submission questions

**1. Debugging & iteration.** My first design had each clause list `evidenceRefs`
pointing into the `evidence[]` array. On the first live run against
`medical_record_01.json`, `gpt-4o-mini` returned three correctly grounded snippets but
`status: not_found` with a summary saying both clauses were missing — it had confused
array positions with candidate indexes, so coverage collapsed to zero. I changed the
contract so each evidence item carries a single `clauseIndex` (evidence → clause) and
derived support in code from *grounded, clause-tagged* snippets. After the change all
four records return the correct status in one LLM call each.

**2. Testing & validation.** I ran all four records with `policy_requirement.txt`
against live `gpt-4o-mini` and checked schema validity, correct `status`, verbatim
snippets, and `partial` vs `not_found`: 01 `evidence_found`, 02 `not_found` with empty
`evidence`, 03 `evidence_found` (evidence only as `T2DM` / "checks sugars 4 times
daily" in note text), 04 `partial` naming the missing clause. The 29 unit tests (LLM
mocked) cover nested traversal and path resolution, grounding (strict/repair/reject),
the coverage-status logic including grounding-driven downgrades, and end-to-end flow
(each status, dropped hallucinations, the JSON repair retry, and the 5-item cap). I
checked the model's `reason`/`summary` wording by eye; everything deterministic is in
the test suite.
