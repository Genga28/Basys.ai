"""Medical Record Policy Evidence Extractor.

An AI-assisted tool that finds policy-relevant evidence in nested medical-record
JSON documents. Heuristics traverse the record and validate grounding; a live LLM
performs semantic matching, multi-clause coverage analysis, and reason/summary text.
"""

__version__ = "1.0.0"
