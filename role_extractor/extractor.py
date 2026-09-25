from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List

from llm_client import llm_client
from prompts import ROLE_EXTRACTION_SYSTEM_PROMPT


@dataclass
class DetectedRole:
    name: str
    confidence: float
    rationale: str


def _parse_llm_json(response: str) -> dict:
    """Extract the first JSON object from an LLM response, tolerating prose wrappers."""
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end > start:
        candidate = response[start : end + 1]
    else:
        candidate = response
    data = json.loads(candidate)
    if not isinstance(data, dict):
        raise json.JSONDecodeError("Expected a JSON object", candidate, 0)
    return data


def _coerce_confidence(value: object, default: float = 0.5) -> float:
    """Convert an LLM-provided confidence to a float clamped to [0, 1]."""
    try:
        confidence = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, confidence))


def extract_roles_from_resume(resume_text: str, max_roles: int = 2) -> List[DetectedRole]:
    """
    Use an LLM to infer up to `max_roles` suitable technical roles from the resume text.
    """
    if not resume_text or not resume_text.strip():
        return [
            DetectedRole(
                name="General Technical Candidate",
                confidence=0.5,
                rationale="No resume content provided.",
            )
        ]

    user_prompt = f"RESUME TEXT:\n\"\"\"\n{resume_text}\n\"\"\"\n\nReturn JSON only."
    response = llm_client.chat(
        system_prompt=ROLE_EXTRACTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=512,
    )

    try:
        data = _parse_llm_json(response)
    except (json.JSONDecodeError, ValueError):
        # Fallback: treat the whole response as a single low-confidence generic role
        return [DetectedRole(name="General Technical Candidate", confidence=0.5, rationale="Fallback role due to parsing error.")]

    roles_data = data.get("roles", [])
    if not isinstance(roles_data, list):
        roles_data = []

    roles: List[DetectedRole] = []
    seen_names: set[str] = set()
    for entry in roles_data:
        if len(roles) >= max_roles:
            break
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        # Drop duplicate roles; the model sometimes repeats a role with casing changes.
        dedupe_key = name.lower()
        if dedupe_key in seen_names:
            continue
        seen_names.add(dedupe_key)
        rationale = str(entry.get("rationale", ""))
        roles.append(
            DetectedRole(name=name, confidence=_coerce_confidence(entry.get("confidence")), rationale=rationale)
        )

    if not roles:
        roles.append(
            DetectedRole(
                name="General Technical Candidate",
                confidence=0.5,
                rationale="Default role when no roles were returned.",
            )
        )

    return roles

