from __future__ import annotations

import json

import pytest

from prompts import ANSWER_EVAL_SYSTEM_PROMPT


def test_role_extraction_returns_parsed_roles(stub_llm):
    from role_extractor import extract_roles_from_resume

    roles = extract_roles_from_resume("Experienced Python developer.")
    assert len(roles) == 1
    assert roles[0].name == "Backend Engineer"
    assert roles[0].confidence == 0.9


def test_role_extraction_respects_max_roles(stub_llm):
    from role_extractor import extract_roles_from_resume

    stub_llm.role_payload = {
        "roles": [
            {"name": "Backend Engineer", "confidence": 0.9, "rationale": "a"},
            {"name": "Data Scientist", "confidence": 0.8, "rationale": "b"},
            {"name": "ML Engineer", "confidence": 0.7, "rationale": "c"},
        ]
    }
    roles = extract_roles_from_resume("resume text", max_roles=2)
    assert len(roles) == 2


def test_role_extraction_confidence_clamped_to_unit_interval(stub_llm):
    from role_extractor import extract_roles_from_resume

    stub_llm.role_payload = {
        "roles": [
            {"name": "Backend Engineer", "confidence": 5.0, "rationale": "a"},
            {"name": "Data Scientist", "confidence": -2, "rationale": "b"},
        ]
    }
    roles = extract_roles_from_resume("resume text", max_roles=2)
    assert roles[0].confidence == 1.0
    assert roles[1].confidence == 0.0


def test_role_extraction_non_numeric_confidence_gets_default(stub_llm):
    from role_extractor import extract_roles_from_resume

    stub_llm.role_payload = {
        "roles": [{"name": "Backend Engineer", "confidence": "high", "rationale": "a"}]
    }
    roles = extract_roles_from_resume("resume text")
    assert roles[0].confidence == 0.5


def test_role_extraction_malformed_json_falls_back_gracefully(stub_llm):
    from role_extractor import extract_roles_from_resume

    def broken(system_prompt, user_prompt, max_tokens=512, **kwargs):
        return "this is not json at all"

    import llm_client

    llm_client.llm_client.chat = broken
    roles = extract_roles_from_resume("resume text")
    assert len(roles) == 1
    assert "General" in roles[0].name


def test_role_extraction_llm_failure_raises_clear_error(stub_llm):
    from role_extractor import extract_roles_from_resume

    import llm_client

    def broken(system_prompt, user_prompt, max_tokens=512, **kwargs):
        raise RuntimeError("provider down")

    llm_client.llm_client.chat = broken
    with pytest.raises(RuntimeError):
        extract_roles_from_resume("resume text")


def test_role_extraction_duplicate_names_removed(stub_llm):
    from role_extractor import extract_roles_from_resume

    stub_llm.role_payload = {
        "roles": [
            {"name": "Backend Engineer", "confidence": 0.9, "rationale": "a"},
            {"name": "backend engineer", "confidence": 0.7, "rationale": "b"},
        ]
    }
    roles = extract_roles_from_resume("resume text")
    assert len(roles) == 1


def test_role_extraction_uses_role_prompt(stub_llm):
    from role_extractor import extract_roles_from_resume

    extract_roles_from_resume("resume text")
    call = stub_llm.calls[-1]
    assert "recruiter" in call["system_prompt"]
    assert "resume text" in call["user_prompt"]
