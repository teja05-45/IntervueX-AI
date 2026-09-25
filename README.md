# IntervueX AI

IntervueX AI is a modular, end-to-end interview platform for evaluating technical candidates using resume parsing, role detection, a structured interview flow with a coding round, RAG-based answer analysis, and final reporting.

## Core features

- Resume parsing from PDF, DOCX, and plain-text inputs (size and corruption validated)
- Role extraction with confidence scores via an LLM, with schema validation and safe fallbacks
- Structured interview flow: warmup question, role-specific technical questions, and a 10-minute coding round
- Voice answer capture in the browser, transcribed with a local Whisper model
- AI-assisted evaluation blending LLM rubric scores, embedding-based semantic similarity, and concept coverage
- Role-wise score aggregation and final report generation
- JSON export of interview answers, PDF report export from the frontend
- Camera-based gaze proctoring in the frontend (optional, warns and stops the interview after 5 warnings)

## System architecture

```mermaid
flowchart TB
    UI[Frontend Dashboard] --> API[FastAPI Backend]
    API --> RP[resume_parser]
    API --> RE[role_extractor]
    API --> IE[interview_engine]
    API --> EV[evaluation_engine]
    API --> RG[report_generator]
    API --> VS[vector_store]
    API --> AU[audio_io]
    API --> CR[coding_round]
    API --> LC[llm_client]
    VS --> EMB[Sentence Transformers]
    AU --> ST[Whisper STT]
    AU --> TTS[pyttsx3 TTS]
```

## Folder structure

- `api.py` — FastAPI server and route definitions
- `config.py` — runtime configuration loaded from environment variables
- `frontend/` — landing page and interview dashboard (static HTML/CSS/JS)
- `interview_engine/` — interview session flow and control logic
- `evaluation_engine/` — scoring and evaluation pipeline
- `report_generator/` — final report formatting
- `resume_parser/` — resume parsing utilities
- `role_extractor/` — role identification logic
- `vector_store/` — Chroma + embedding-backed retrieval
- `audio_io/` — speech-to-text and text-to-speech handling
- `coding_round/` — coding round question bank loader
- `llm_client/` — LLM provider abstraction (Groq, Ollama)
- `prompts/` — evaluation, role extraction, and summary prompt templates
- `tests/` — pytest suite (unit + API integration tests)

## Interview flow

1. A candidate uploads a resume; the backend extracts text and detects roles.
2. The interviewer asks a warmup question, then role-specific technical questions (60 seconds each, answered by voice).
3. A 10-minute coding round with a written answer closes the interview.
4. Each technical answer is evaluated with a blend of LLM rubric score (70%), semantic similarity against the stored ideal answer (30%), and concept coverage.
5. The system produces a per-role report and overall score. Warmup and coding-round answers are recorded but not scored.

## RAG architecture

- Questions and ideal answers are stored in a Chroma vector database with role metadata.
- Embeddings are generated with Sentence Transformers (`all-MiniLM-L6-v2` by default).
- The evaluator compares candidate responses against the stored ideal answer embedding for each question.
- The shared embedder instance is cached process-wide, so repeated store creation is cheap.

## Technical stack

- **Backend:** Python 3.11+, FastAPI
- **Frontend:** HTML, CSS, JavaScript (no build step)
- **Vector DB:** Chroma
- **Embeddings:** Sentence Transformers
- **LLM integration:** Groq (hosted) or Ollama (local, OpenAI-compatible endpoint)
- **Audio:** OpenAI Whisper for transcription, pyttsx3 for optional local TTS
- **File parsing:** pdfplumber (PDF), python-docx (DOCX)

## Configuration

Copy `.env.example` to `.env` and adjust. Key settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | `groq` or `ollama` |
| `GROQ_API_KEY` | — | Required when provider is `groq` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Chat model name |
| `LLM_TEMPERATURE` | `0.2` | Clamped to `[0, 2]` |
| `LLM_TIMEOUT` | `30` | Request timeout in seconds |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `VECTOR_STORE_DIR` | `vector_store/chroma_db` | Chroma persistence directory |
| `VECTOR_COLLECTION_NAME` | `interview_questions` | Chroma collection name |
| `WHISPER_MODEL` | `base` | Whisper model size |
| `CODING_QUESTION_FILES` | see `.env.example` | Semicolon-separated coding round PDFs |
| `ROLE_QUESTION_DIR` | `data/role_questions` | Folder of role question PDFs |
| `ANSWER_LOG_DIR` | `interview_logs` | Runtime answer log directory |

If `GROQ_API_KEY` is missing, the API still starts; LLM-dependent routes return `503` with a clear message until a key is configured.

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install FFmpeg (required for audio transcription)

Whisper decodes audio through FFmpeg.

#### Windows

```powershell
winget install Gyan.FFmpeg
ffmpeg -version
```

#### Linux (Ubuntu/Debian)

```bash
sudo apt update && sudo apt install ffmpeg
```

#### macOS

```bash
brew install ffmpeg
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# then edit .env and set GROQ_API_KEY (or switch LLM_PROVIDER to ollama)
```

## Initializing the vector store

```bash
python -m vector_store.init_vector_store
```

This loads questions from `data/role_questions/` (PDFs, one role per folder or filename) plus the built-in question bank. The command is idempotent: re-running it refreshes metadata without duplicating questions.

## Running the backend

```bash
python -m uvicorn api:app --reload --port 8000
```

The API also serves the frontend at `http://localhost:8000/` — opening that URL directly is enough for the full experience.

## Running the frontend separately (optional)

```bash
cd frontend
python -m http.server 5500
```

The frontend calls `window.location.origin` by default, so serve it behind the same host as the API (or proxy it) when using this mode.

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness check |
| `POST` | `/resume/parse` | Extract raw + cleaned text from an uploaded resume |
| `POST` | `/resume/analyze` | Parse a resume and detect roles in one step |
| `POST` | `/roles/extract` | Detect roles from raw resume text |
| `POST` | `/interview/start` | Create a session (accepts roles or resume text) |
| `GET` | `/interview/{session_id}/question` | Fetch the next question (JSON `null` when finished) |
| `POST` | `/interview/{session_id}/answer` | Submit a text answer |
| `POST` | `/interview/{session_id}/answer/audio` | Submit a recorded audio answer (webm/ogg/wav) |
| `GET` | `/interview/{session_id}/report` | Generate the evaluation report |
| `GET` | `/interview/{session_id}/export` | Download answers as a JSON attachment |
| `DELETE` | `/interview/{session_id}` | Delete the session |

Uploads are limited to 10 MB. Answers to a question can only be submitted once (repeat submissions return `409`). Audio uploads with unsupported MIME types return `415`; undecodable audio returns `422`.

## Evaluation logic

Each technical answer is scored as:

- LLM rubric score on 0–2 (70% weight), with a guardrail that upgrades false zeros when similarity or concept coverage is high,
- embedding similarity against the stored ideal answer mapped to 0–2 (30% weight),
- blended and scaled to 0–100 per question.

Role aggregates sum per-question scores and normalize against `100 × answered questions`. Roles without scores (warmup, coding round) appear in the report with zeroed totals.

## Testing

```bash
pytest
```

The suite uses stubbed LLM responses and a deterministic fake embedder, so no API key or model download is required. Tests marked `slow` (none by default) may load real models.

A compile check is also useful:

```bash
python -m compileall api.py config.py audio_io coding_round evaluation_engine interview_engine llm_client prompts report_generator resume_parser role_extractor vector_store
```

## Docker

```bash
docker build -t intervue-ai .
docker run -p 7860:7860 -e GROQ_API_KEY=your_key intervue-ai
```

The image installs FFmpeg, seeds the vector store at build time, and starts uvicorn on port 7860 (override with `PORT`).

## Known limitations

- In-memory session store: sessions are lost on backend restart and are not shared across workers. Run a single uvicorn worker.
- Scanned/image-only resume PDFs produce no text and are rejected with a clear error.
- Whisper runs locally on CPU by default; the first audio answer may take longer while the model loads.
- Camera proctoring is advisory (client-side only) and can be bypassed.
- Evaluation quality depends on the configured LLM; malformed model output falls back to conservative defaults.

## Troubleshooting

- **`GROQ_API_KEY is not set` on answer submission** — the provider is not configured. Set the key in `.env` or switch `LLM_PROVIDER=ollama`.
- **`Audio could not be decoded`** — the uploaded recording is corrupt or in an unsupported container; check that FFmpeg is installed.
- **`No readable text found in the resume`** — the PDF is likely scanned images; upload a text-based PDF or DOCX.
- **Slow `/interview/start`** — the first store creation downloads/loads the embedding model; subsequent requests reuse the cached model.
- **Interview shows fewer technical questions than expected** — the question pool for the detected role was exhausted; the interview skips ahead to the coding round instead of stalling.
