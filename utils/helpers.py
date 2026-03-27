"""
utils/helpers.py
────────────────
Shared utility functions used across the project.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from typing import Any


def load_env() -> None:
    """Load .env file if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # dotenv optional; keys may come from shell environment


def get_env(key: str, default: str | None = None, required: bool = False) -> str | None:
    """
    Retrieve an environment variable with optional enforcement.

    Args:
        key:      Variable name.
        default:  Fallback value when not set.
        required: Raise ValueError when True and variable is missing.
    """
    value = os.getenv(key, default)
    if required and not value:
        raise ValueError(
            f"Required environment variable '{key}' is not set. "
            f"Copy .env.example → .env and fill in your keys."
        )
    return value


def safe_json_parse(text: str) -> dict[str, Any]:
    """
    Robustly parse a JSON string that may be wrapped in markdown code fences.

    Returns an empty dict on failure so callers can handle gracefully.
    """
    # Strip ```json … ``` or ``` … ``` wrappers if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Last-ditch: try to find the first {...} block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


def truncate(text: str, max_chars: int = 3000) -> str:
    """Truncate text to *max_chars* with a clean cut at the last sentence."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    # Try to end on a sentence boundary
    last_period = truncated.rfind(".")
    if last_period > max_chars * 0.7:
        return truncated[: last_period + 1] + " [truncated]"
    return truncated + " [truncated]"


def format_sources_for_display(source_summaries: list[dict]) -> str:
    """Convert a list of source-summary dicts into a readable markdown string."""
    lines: list[str] = []
    for i, src in enumerate(source_summaries, 1):
        url = src.get("source_url", "Unknown URL")
        summary = src.get("summary", "No summary available.")
        findings = src.get("key_findings", [])
        lines.append(f"**Source {i}**: {url}")
        lines.append(f"*{summary}*")
        if findings:
            for f in findings[:3]:  # top 3 findings per source
                lines.append(f"  - {f}")
        lines.append("")
    return "\n".join(lines)


def wrap_text(text: str, width: int = 80) -> str:
    """Wrap long text for terminal display."""
    return textwrap.fill(text, width=width)
