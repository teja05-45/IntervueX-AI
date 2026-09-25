from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional
from datetime import datetime

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llm_client import LLMError

from audio_io import AudioTranscriptionError, transcribe_audio_file
from evaluation_engine import AnswerEvaluator
from interview_engine import InterviewSession, QuestionWithEvaluation
from report_generator import generate_report
from resume_parser import parse_resume_file
from resume_parser.parser import ResumeParseError
from role_extractor import DetectedRole, extract_roles_from_resume
from vector_store import InterviewVectorStore, QuestionRecord


app = FastAPI(title="AI Interview Agent API", version="1.0.0")

# The API serves the frontend itself; CORS is only needed for separately
# hosted frontends. Credentials are not used by this API, so wildcard origins
# remain safe here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@dataclass
class SessionState:
    session: InterviewSession
    evaluator: AnswerEvaluator
    created_at: float
    answer_log_path: Optional[str] = None
    evaluation_saved: bool = False
    report_cache: Optional[Dict[str, object]] = None


_SESSIONS: Dict[str, SessionState] = {}
_sessions_lock = threading.Lock()

# Maximum accepted upload size for resumes and audio (10 MB).
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Audio MIME types the frontend MediaRecorder can produce.
ALLOWED_AUDIO_TYPES = ("audio/webm", "audio/ogg", "audio/wav", "audio/x-wav", "audio/wave")

logger = logging.getLogger("interview_api")

# Answer log directory for interview artifacts (git-ignored runtime data).
ANSWER_LOG_DIR = os.getenv("ANSWER_LOG_DIR", "interview_logs")


class RoleInput(BaseModel):
    name: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""


class StartInterviewRequest(BaseModel):
    resume_text: Optional[str] = None
    roles: Optional[List[RoleInput]] = None
    max_roles: int = Field(default=2, ge=1, le=5)


class StartInterviewResponse(BaseModel):
    session_id: str
    roles: List[RoleInput]
    total_questions: int


class QuestionResponse(BaseModel):
    id: str
    role: str
    question: str
    difficulty: str
    expected_concepts: List[str]


class AnswerRequest(BaseModel):
    question_id: str
    answer_text: str = Field(..., min_length=1)


class AnswerResponse(BaseModel):
    question_id: str
    has_more_questions: bool


async def _read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, enforcing the size limit."""
    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file is too large (limit 10 MB).")
    return file_bytes


def _get_session_state(session_id: str) -> SessionState:
    with _sessions_lock:
        state = _SESSIONS.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found.")
    return state


def _evaluate_and_record(
    state: SessionState,
    item: QuestionWithEvaluation,
    answer_text: str,
) -> None:
    """Evaluate one answer (or record it unscored) and store it on the session.

    Shared by the text and audio answer routes so both follow identical rules:
    warmup and coding-round answers are stored unscored, everything else is
    scored by the evaluator. LLM failures raise LLMError so the route can map
    them to a 503 without corrupting session state.
    """
    if item.question.id == "warmup_1" or item.question.role == "coding_round":
        state.session.record_answer_evaluation(
            question_id=item.question.id,
            answer_text=answer_text,
            score=None,
            reasoning=None,
            strengths=[],
            weaknesses=[],
        )
        return

    eval_result = state.evaluator.evaluate_answer(
        question_id=item.question.id,
        role_name=item.question.role,
        question=item.question.question,
        ideal_answer=item.question.ideal_answer,
        expected_concepts=item.question.expected_concepts,
        candidate_answer=answer_text,
    )
    state.session.record_answer_evaluation(
        question_id=item.question.id,
        answer_text=answer_text,
        score=int(eval_result["score"]),
        reasoning=str(eval_result["reasoning"]),
        strengths=list(eval_result["strengths"]),
        weaknesses=list(eval_result["weaknesses"]),
    )


def _question_to_response(question: QuestionRecord) -> QuestionResponse:
    return QuestionResponse(
        id=question.id,
        role=question.role,
        question=question.question,
        difficulty=question.difficulty,
        expected_concepts=question.expected_concepts,
    )


def _find_question(session: InterviewSession, question_id: str) -> Optional[QuestionWithEvaluation]:
    for qlist in session.questions_by_role.values():
        for item in qlist:
            if item.question.id == question_id:
                return item
    return None


def _init_answer_log(state: SessionState) -> None:
    os.makedirs(ANSWER_LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(ANSWER_LOG_DIR, f"interview_answers_{timestamp}.json")
    roles = [r.name for r in state.session.roles]
    payload = {
        "started_at": datetime.now().isoformat(),
        "roles": roles,
        "answers": [],
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    state.answer_log_path = log_path


def _append_answer_log(
    state: SessionState,
    item: QuestionWithEvaluation,
    answer_text: str,
    was_timeout: bool,
) -> None:
    log_path = state.answer_log_path
    if not log_path:
        return
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.warning("Answer log %s unreadable; starting a fresh log.", log_path)
        payload = {"started_at": datetime.now().isoformat(), "roles": [], "answers": []}

    payload["answers"].append(
        {
            "question_id": item.question.id,
            "role": item.question.role,
            "question": item.question.question,
            "answer_text": answer_text,
            "was_timeout": was_timeout,
            "answered_at": datetime.now().isoformat(),
        }
    )
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_evaluation_json(state: SessionState) -> None:
    if state.evaluation_saved:
        return
    log_path = state.answer_log_path
    if not log_path:
        return
    directory, filename = os.path.split(log_path)
    if not filename.startswith("interview_answers_"):
        logger.warning("Unexpected answer log name %s; skipping evaluation dump.", filename)
        return
    eval_path = os.path.join(directory, filename.replace("interview_answers_", "interview_evaluation_", 1))
    data = state.session.to_serializable()
    try:
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError as exc:
        logger.warning("Could not write evaluation JSON %s: %s", eval_path, exc)
        return
    state.evaluation_saved = True


@app.exception_handler(LLMError)
def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    logger.error("LLM failure on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": {"message": str(exc)}})


@app.exception_handler(ResumeParseError)
def resume_parse_error_handler(request: Request, exc: ResumeParseError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": {"message": str(exc)}})


@app.exception_handler(Exception)
def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Never leak internals to clients; keep the detail in server logs.
    logger.error("Unhandled error on %s: %r", request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": {"message": "Internal server error."}})


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/resume/parse")
async def parse_resume(file: UploadFile = File(...)) -> Dict[str, str]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file with a name is required.")
    file_bytes = await _read_upload(file)
    raw, cleaned = parse_resume_file(file.filename, file_bytes)
    return {"raw_text": raw, "cleaned_text": cleaned}


@app.post("/resume/analyze")
async def analyze_resume(file: UploadFile = File(...)) -> Dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file with a name is required.")
    file_bytes = await _read_upload(file)
    raw, cleaned = parse_resume_file(file.filename, file_bytes)
    roles = extract_roles_from_resume(cleaned)
    return {
        "raw_text": raw,
        "cleaned_text": cleaned,
        "roles": [RoleInput(name=r.name, confidence=r.confidence, rationale=r.rationale) for r in roles],
    }


class RolesExtractRequest(BaseModel):
    resume_text: str = Field(min_length=1)
    max_roles: int = Field(default=2, ge=1, le=5)


@app.post("/roles/extract")
def extract_roles(payload: RolesExtractRequest) -> Dict[str, object]:
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is required.")
    roles = extract_roles_from_resume(payload.resume_text, max_roles=payload.max_roles)
    return {
        "roles": [RoleInput(name=r.name, confidence=r.confidence, rationale=r.rationale) for r in roles],
    }


@app.post("/interview/start", response_model=StartInterviewResponse)
def start_interview(payload: StartInterviewRequest) -> StartInterviewResponse:
    roles: List[DetectedRole] = []
    if payload.roles:
        roles = [DetectedRole(name=r.name, confidence=r.confidence, rationale=r.rationale) for r in payload.roles]
    elif payload.resume_text:
        roles = extract_roles_from_resume(payload.resume_text, max_roles=payload.max_roles)

    if not roles:
        raise HTTPException(status_code=400, detail="Provide roles or resume_text to start an interview.")

    store = InterviewVectorStore()
    if not store.seed_if_empty() and store.count() == 0:
        logger.error("Vector store is empty: question retrieval will fail for new roles.")
    session = InterviewSession(roles=roles, store=store)
    evaluator = AnswerEvaluator(store=store)

    session_id = str(uuid.uuid4())
    state = SessionState(session=session, evaluator=evaluator, created_at=time.time())
    _init_answer_log(state)
    with _sessions_lock:
        _SESSIONS[session_id] = state

    total_questions = sum(session.questions_per_role.values()) + 1
    response_roles = [RoleInput(name=r.name, confidence=r.confidence, rationale=r.rationale) for r in roles]
    return StartInterviewResponse(session_id=session_id, roles=response_roles, total_questions=total_questions)


@app.get("/interview/{session_id}/question", response_model=Optional[QuestionResponse])
def get_next_question(session_id: str) -> Optional[QuestionResponse]:
    state = _get_session_state(session_id)
    question = state.session.get_next_question()
    if not question:
        return None
    return _question_to_response(question)


@app.post("/interview/{session_id}/answer", response_model=AnswerResponse)
def submit_answer(session_id: str, payload: AnswerRequest) -> AnswerResponse:
    state = _get_session_state(session_id)
    item = _find_question(state.session, payload.question_id)
    if not item:
        raise HTTPException(status_code=404, detail="Question not found for this session.")
    if item.answer_text is not None:
        raise HTTPException(status_code=409, detail="This question has already been answered.")

    answer_text = payload.answer_text.strip() or "(No answer - empty submission)"
    _evaluate_and_record(state, item, answer_text)
    _append_answer_log(
        state,
        item,
        answer_text,
        was_timeout="(No answer - time expired)" in answer_text,
    )

    return AnswerResponse(
        question_id=item.question.id,
        has_more_questions=state.session.has_more_questions(),
    )


@app.post("/interview/{session_id}/answer/audio", response_model=AnswerResponse)
async def submit_audio_answer(session_id: str, question_id: str, file: UploadFile = File(...)) -> AnswerResponse:
    state = _get_session_state(session_id)
    item = _find_question(state.session, question_id)
    if not item:
        raise HTTPException(status_code=404, detail="Question not found for this session.")
    if item.answer_text is not None:
        raise HTTPException(status_code=409, detail="This question has already been answered.")
    if item.question.role == "coding_round":
        raise HTTPException(
            status_code=400,
            detail="Coding round accepts text answers only. Use /interview/{session_id}/answer.",
        )

    content_type = (file.content_type or "").lower().split(";")[0].strip()
    if content_type and not content_type.startswith(ALLOWED_AUDIO_TYPES):
        raise HTTPException(status_code=415, detail=f"Unsupported audio type: {content_type}")

    file_bytes = await _read_upload(file)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    suffix = ".ogg" if "ogg" in content_type else (".wav" if "wav" in content_type else ".webm")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        temp_path = tmp.name
    try:
        answer_text = transcribe_audio_file(temp_path)
    except AudioTranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
    if not answer_text:
        raise HTTPException(status_code=422, detail="Transcription returned empty text.")

    _evaluate_and_record(state, item, answer_text)
    _append_answer_log(
        state,
        item,
        answer_text,
        was_timeout=False,
    )

    return AnswerResponse(
        question_id=item.question.id,
        has_more_questions=state.session.has_more_questions(),
    )


@app.get("/interview/{session_id}/report")
def get_report(session_id: str) -> Dict[str, object]:
    state = _get_session_state(session_id)
    serializable = state.session.to_serializable()
    role_results = state.evaluator.aggregate_role_scores(serializable)
    final_summary = state.evaluator.generate_final_summary(serializable, role_results)
    _write_evaluation_json(state)
    report = generate_report(serializable, role_results, final_summary=final_summary)
    state.report_cache = report
    return report


@app.get("/interview/{session_id}/export")
def export_interview(session_id: str) -> JSONResponse:
    """Download the session's answers as a JSON file attachment."""
    state = _get_session_state(session_id)
    data = state.session.to_serializable()
    headers = {
        "Content-Disposition": f'attachment; filename="interview_answers_{session_id[:8]}.json"'
    }
    return JSONResponse(content=data, headers=headers)


@app.delete("/interview/{session_id}")
def delete_session(session_id: str) -> Dict[str, str]:
    with _sessions_lock:
        if session_id in _SESSIONS:
            del _SESSIONS[session_id]
            return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Session not found.")


app.mount("/", StaticFiles(directory="frontend", html=True), name="static")


#python -m uvicorn api:app --reload --port 8000


# cd frontend
# python -m http.server 5500

# python -m vector_store.init_vector_store
