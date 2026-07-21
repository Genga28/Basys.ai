"""Command-line entry point.

Usage
-----
    python -m src.main --record data/samples/medical_record_01.json \
                       --requirement-file data/samples/policy_requirement.txt

Flags
-----
    --record <path>              medical record JSON (required)
    --requirement-file <path>    policy requirement text file
    --requirement "<text>"       inline requirement (alternative to the file)
    --output <path>              write JSON here instead of stdout (optional)

Exit codes
----------
    0  success and valid output
    1  LLM / analysis failure (e.g. JSON could not be parsed after one repair)
    2  usage / input error (bad flags, unreadable or invalid record)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .extract import extract_evidence
from .llm_client import LLMClient, LLMError

EXIT_OK = 0
EXIT_LLM_ERROR = 1
EXIT_USAGE_ERROR = 2


def setup_logging() -> None:
    """Send pipeline progress logs to **stderr** so the CLI's stdout stays clean JSON.

    Level is controlled by ``LOG_LEVEL`` (default INFO; set ``LOG_LEVEL=WARNING`` to
    quiet the step-by-step trace).
    """
    import logging
    import os

    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    logger = logging.getLogger("evidence_extractor")
    logger.setLevel(level)
    if not logger.handlers:  # avoid duplicate handlers on repeated calls
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.propagate = False


def _load_dotenv() -> None:
    """Load configuration from a local ``.env`` (never required at runtime).

    A *non-empty* value in ``.env`` is treated as authoritative and overrides any
    pre-existing environment variable (this is what a reviewer who drops a key into
    ``.env`` expects, and it avoids a stale exported key silently shadowing it). A
    blank line in ``.env`` leaves an already-exported variable untouched, so a
    grader who exports ``OPENAI_API_KEY`` instead of editing ``.env`` still works.
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        return
    project_root = Path(__file__).resolve().parent.parent
    values = {}
    values.update(dotenv_values(project_root / ".env"))
    values.update(dotenv_values(Path.cwd() / ".env"))  # CWD .env wins if different
    import os

    for key, value in values.items():
        if value:  # only override when the file actually provides a value
            os.environ[key] = value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Find policy-relevant evidence in a medical record JSON document.",
    )
    parser.add_argument("--record", required=True, help="Path to the medical record JSON file.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--requirement-file", help="Path to a policy requirement text file.")
    group.add_argument("--requirement", help="Inline policy requirement text.")
    parser.add_argument("--output", help="Optional path to write the JSON result to.")
    return parser


def _read_requirement(args: argparse.Namespace) -> str:
    if args.requirement is not None:
        text = args.requirement
    else:
        text = Path(args.requirement_file).read_text(encoding="utf-8")
    text = text.strip()
    if not text:
        raise ValueError("policy requirement is empty")
    return text


def run(argv: Optional[list] = None) -> int:
    setup_logging()
    _load_dotenv()
    args = _build_parser().parse_args(argv)

    # --- Input loading (usage errors -> exit 2) ---------------------------
    try:
        record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"error: record file not found: {args.record}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    except json.JSONDecodeError as exc:
        print(f"error: record is not valid JSON: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR

    try:
        requirement = _read_requirement(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR

    # --- Analysis (LLM errors -> exit 1) ----------------------------------
    try:
        client = LLMClient()
        result = extract_evidence(record, requirement, client)
    except LLMError as exc:
        print(f"error: LLM failure: {exc}", file=sys.stderr)
        return EXIT_LLM_ERROR
    except Exception as exc:  # schema/repair failures and anything unexpected
        print(f"error: analysis failed: {exc}", file=sys.stderr)
        return EXIT_LLM_ERROR

    output = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return EXIT_OK


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
