"""Optional FastAPI wrapper around the extractor (the CLI remains the primary UI).

Run it locally:

    python -m uvicorn src.api:app --port 8000
    # or simply:  python -m src.api

The API is file-based: upload the medical record as a .json file and the policy as a
.txt file. (Inline *text* requirements are handled by the CLI — see src/main.py.)

Both this API and the CLI call the same core `extract_evidence()`.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .extract import extract_evidence
from .llm_client import LLMClient, LLMError
from .main import _load_dotenv, setup_logging

app = FastAPI(
    title="Medical Record Policy Evidence Extractor",
    version="1.0.0",
    description="Upload a medical record (.json) and a policy requirement (.txt) to get grounded evidence.",
)

log = logging.getLogger("evidence_extractor")


@app.on_event("startup")
def _startup() -> None:
    # Configure step-by-step logging + load .env (API keys / LLM config) at boot.
    setup_logging()
    _load_dotenv()
    log.info("API ready | POST /extract (upload record .json + requirement .txt)")


def _analyze(record: Any, requirement: str) -> Dict[str, Any]:
    """Shared analysis path with normalised HTTP error handling."""
    requirement = (requirement or "").strip()
    if not requirement:
        raise HTTPException(status_code=400, detail="requirement is empty")
    if not isinstance(record, dict):
        raise HTTPException(status_code=400, detail="record must be a JSON object")
    try:
        return extract_evidence(record, requirement, LLMClient())
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"LLM failure: {exc}") from exc
    except Exception as exc:  # schema/repair and unexpected failures
        raise HTTPException(status_code=500, detail=f"analysis failed: {exc}") from exc


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/extract")
async def extract(
    record: UploadFile = File(..., description="Medical record JSON file (.json)."),
    requirement_file: Optional[UploadFile] = File(
        None, description="Policy requirement text file (.txt)."
    ),
    requirement: Optional[str] = Form(
        None, description="Inline requirement text (optional; used if no .txt file is uploaded)."
    ),
) -> Dict[str, Any]:
    """Analyse an uploaded medical record against a policy requirement.

    Attach the record as a `.json` file. Provide the policy either as a `.txt` file
    (`requirement_file`) or as the `requirement` text field.
    """
    log.info(
        "REQUEST POST /extract | record=%r requirement_file=%r inline_requirement=%s",
        record.filename,
        requirement_file.filename if requirement_file else None,
        bool(requirement),
    )

    # --- read + parse the record JSON file ---
    raw = await record.read()
    try:
        record_obj = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="record file is not UTF-8 text")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"record file is not valid JSON: {exc}")

    # --- read the requirement (uploaded .txt wins over the inline field) ---
    text = requirement
    if requirement_file is not None:
        rf = await requirement_file.read()
        try:
            text = rf.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="requirement file is not UTF-8 text")
    if not text or not text.strip():
        raise HTTPException(
            status_code=400,
            detail="provide a policy: upload requirement_file (.txt) or fill the requirement field",
        )

    return _analyze(record_obj, text)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
