from __future__ import annotations

import json
import re

from prompts import (
    ANSWER_EVAL_SYSTEM_PROMPT,
    FINAL_SUMMARY_SYSTEM_PROMPT,
    QUESTION_SELECTION_SYSTEM_PROMPT,
    ROLE_EXTRACTION_SYSTEM_PROMPT,
)


def test_role_extraction_prompt_lists_allowed_roles():
    for role in ("Backend Engineer", "Data Scientist", "ML Engineer"):
        assert role in ROLE_EXTRACTION_SYSTEM_PROMPT


def test_role_extraction_prompt_requests_json():
    assert '"roles"' in ROLE_EXTRACTION_SYSTEM_PROMPT


def test_evaluation_promptdefines_score_scale():
    assert '"score"' in ANSWER_EVAL_SYSTEM_PROMPT
    for value in ("0", "1", "2"):
        assert value in ANSWER_EVAL_SYSTEM_PROMPT


def test_final_summary_prompt_avoids_json_output():
    assert "Do not include JSON" in FINAL_SUMMARY_SYSTEM_PROMPT


def test_question_selection_prompt_defines_schema():
    assert '"selected_id"' in QUESTION_SELECTION_SYSTEM_PROMPT


def test_prompts_are_nonempty_and_reasonable():
    for prompt in (
        ROLE_EXTRACTION_SYSTEM_PROMPT,
        ANSWER_EVAL_SYSTEM_PROMPT,
        FINAL_SUMMARY_SYSTEM_PROMPT,
        QUESTION_SELECTION_SYSTEM_PROMPT,
    ):
        assert len(prompt.strip()) > 50
