# IntervueX AI

IntervueX AI is a modular, end-to-end interview platform for evaluating technical candidates using resume parsing, role detection, structured interview flow, RAG-based answer analysis, and final reporting. The project is designed to preserve a clean separation between the frontend experience and the backend pipeline while keeping the workflow production-friendly.

## Why this project exists

Hiring teams often struggle with inconsistent interview quality, manual scoring, and poor candidate signal capture. This system addresses that by combining:

- automated resume understanding,
- role-based interview targeting,
- audio-driven candidate responses,
- semantic evaluation of answers, and
- structured reporting that highlights strengths and skill gaps.

## Product overview

The platform accepts a resume, detects the most relevant technical roles, runs a guided interview, and produces a report that summarizes candidate performance. The workflow is intentionally simple for end users while remaining flexible for engineers and product teams.

## Core features

- Resume parsing from PDF and DOCX inputs
- Role extraction and confidence scoring
- Structured technical interview flow
- Voice-based answer capture and transcription
- AI-assisted evaluation with semantic matching
- Role-wise score aggregation
- Final report generation and JSON export
- A premium, responsive frontend experience

## System architecture

The architecture is split into four major layers:

1. **Input and parsing layer**
   - Resume upload handling
   - Text extraction and normalization

2. **Role intelligence layer**
   - Role inference from resume content
   - Confidence ranking for candidate fit

3. **Interview execution layer**
   - Question selection
   - Session management
   - Answer capture and processing

4. **Evaluation and reporting layer**
   - Semantic scoring
   - Role-aware result aggregation
   - Final summary generation

### High-level system flow

```mermaid
flowchart LR
    A[Resume Upload] --> B[Resume Parsing]
    B --> C[Role Extraction]
    C --> D[Interview Session Init]
    D --> E[Question Selection]
    E --> F[Candidate Answer Capture]
    F --> G[Answer Evaluation]
    G --> H[Score Aggregation]
    H --> I[Final Report]
```

### Component architecture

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
    API --> LC[llm_client]
    VS --> EMB[Sentence Transformers]
    AU --> ST[Whisper / TTS]
```

## Folder structure

- `api.py` — FastAPI server and route definitions
- `config.py` — runtime configuration values
- `frontend/` — landing page and interview interface
- `interview_engine/` — interview session flow and control logic
- `evaluation_engine/` — scoring and evaluation pipeline
- `report_generator/` — final report formatting
- `resume_parser/` — resume parsing utilities
- `role_extractor/` — role identification logic
- `vector_store/` — Chroma + embedding-backed retrieval
- `audio_io/` — speech-to-text and text-to-speech handling
- `llm_client/` — LLM provider integration
- `prompts/` — evaluation and role prompt templates

## How the interview pipeline works

1. A candidate uploads a resume.
2. The backend extracts text and identifies likely roles.
3. The platform selects role-specific interview questions.
4. The interviewer presents questions one at a time.
5. Candidate responses are captured and processed.
6. Each answer is evaluated using semantic similarity and role context.
7. The system produces a per-role summary and overall score.

### Interview workflow diagram

```mermaid
sequenceDiagram
    participant Candidate
    participant Frontend
    participant API
    participant InterviewEngine
    participant VectorStore
    participant Evaluator

    Candidate->>Frontend: Upload resume
    Frontend->>API: POST /resume/analyze
    API->>InterviewEngine: Initialize session
    InterviewEngine->>VectorStore: Fetch relevant questions
    Frontend->>Candidate: Present first question
    Candidate->>Frontend: Answer question
    Frontend->>API: Submit answer
    API->>Evaluator: Score response
    Evaluator-->>API: Score + rationale
    API-->>Frontend: Next question or report
```

## RAG architecture

The project uses a retrieval-augmented pipeline to evaluate answers in a way that is grounded in relevant interview context.

- Questions and ideal answers are stored in a vector database.
- Embeddings are generated with Sentence Transformers.
- The vector store retrieves semantically relevant examples for each answer.
- The evaluator compares candidate responses against the stored knowledge base.

This allows the system to remain consistent, structured, and role-aware during scoring.

### RAG retrieval flow

```mermaid
flowchart TD
    Q[Question / Answer Context] --> E1[Embedding Model]
    E1 --> IDX[Vector Index]
    IDX --> RET[Retrieve Similar Examples]
    RET --> SCORE[Semantic Matching]
    SCORE --> REPORT[Role-aware Scoring]
```

## System design topics

### Data flow design

- Resume text is normalized before any role inference occurs.
- Interview session state is maintained server-side to preserve consistency.
- Answer artifacts and report payloads are kept separate so the UI can export them independently.

### Scalability considerations

- The current design separates retrieval, reasoning, and presentation concerns for easier scaling.
- The vector store can be expanded with additional question corpora without changing the interview loop.
- Background processing can be introduced later for heavier evaluation tasks.

### Reliability and error handling

- Audio capture failures, resume parsing failures, and missing session data should be handled gracefully.
- The frontend presents explicit messages for connectivity or processing issues.
- Backend routes should continue to work even if a specific evaluation step is unavailable.

### Observability and maintainability

- Logs and structured outputs make it easier to track evaluation behavior.
- Separating prompt logic, scoring logic, and report generation improves long-term maintainability.
- Clean frontend states help keep the user experience predictable during long-running workflows.

## Technical stack

- **Backend:** Python, FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Vector DB:** Chroma
- **Embeddings:** Sentence Transformers
- **LLM integration:** Groq or local-compatible providers
- **Audio:** Whisper-based transcription and local TTS
- **File parsing:** PDF and DOCX support

## Configuration

The app uses environment variables for configuration and defaults. Typical settings include:

- `LLM_MODEL`
- `LLM_TEMPERATURE`
- `EMBEDDING_MODEL`
- `VECTOR_STORE_DIR`
- `VECTOR_COLLECTION_NAME`
- `WHISPER_MODEL`
- `CODING_QUESTION_FILES`

### LLM provider guidance

The recommended provider setup is:

- `groq` for hosted inference, or
- `ollama` for local-compatible inference.

The project can operate with the configured local or hosted inference setup without requiring any provider-specific API key flow for the main interview experience.

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

---

### 2. Install FFmpeg (Required for audio processing)

This project uses audio transcription through Whisper-based processing, which requires FFmpeg to be installed on your system.

#### Windows

Using Winget:

```powershell
winget install Gyan.FFmpeg
```

Verify installation:

```powershell
ffmpeg -version
```

If you are working inside a virtual environment and FFmpeg is not detected, add it temporarily:

```powershell
$env:Path += ";C:\Users\<your_username>\scoop\shims"
```

#### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install ffmpeg
```

Verify installation:

```bash
ffmpeg -version
```

#### macOS

Using Homebrew:

```bash
brew install ffmpeg
```

Verify installation:

```bash
ffmpeg -version
```

> FFmpeg is required for audio recording, speech-to-text transcription, and processing candidate voice responses.

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure environment variables

Create a `.env` file with the settings you need for your environment.

Example:

```env
GROQ_API_KEY=your_groq_api_key_here
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.2
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_STORE_DIR=vector_store/chroma_db
VECTOR_COLLECTION_NAME=interview_questions
WHISPER_MODEL=base
```

> If you are using Ollama, point the runtime configuration to a compatible local endpoint and model name.

## Initializing the vector store

Before running the backend, initialize the database:

```bash
python -m vector_store.init_vector_store
```

This will load embedded question data and prepare the retrieval store for interview use.

## Running the backend

Start the API server:

```bash
python -m uvicorn api:app --reload --port 8000
```

The API will expose the interview routes used by the frontend.

## Running the frontend

The frontend is served from the `frontend/` directory.

```bash
cd frontend
python -m http.server 5500
```

You can then open the application in a browser and use the dashboard flow.

## API flow overview

The main flow looks like this:

1. `POST /resume/analyze` — upload a resume and detect roles
2. `POST /interview/start` — initialize the interview session
3. `GET /interview/{session_id}/question` — fetch the next question
4. `POST /interview/{session_id}/answer` — submit text answers
5. `POST /interview/{session_id}/answer/audio` — submit recorded audio answers
6. `GET /interview/{session_id}/report` — generate evaluation output
7. `GET /interview/{session_id}/export` — download interview answers

## Interview evaluation logic

Each answer is evaluated against the expected knowledge structure for the selected role. The scoring approach combines:

- semantic similarity,
- role-specific context,
- question difficulty,
- normalized scoring across the interview set.

The result is a role-wise score summary that helps teams understand candidate readiness.

## Scoring methodology

The project computes normalized performance with the following logic:

- each answer contributes a score based on semantic alignment,
- question-level metrics are accumulated,
- totals are normalized against the role-specific maximum,
- the final output presents both raw and normalized view points.

## Audio processing

Audio responses are handled using local transcription and playback infrastructure. This keeps the candidate experience responsive while avoiding unnecessary external dependencies for the interview flow.

## Future improvements

Potential areas for extension include:

- richer analytics dashboards,
- interviewer coaching recommendations,
- multi-language support,
- stronger real-time scoring signals,
- custom enterprise evaluation rubric configuration.

## Scalability notes

The current design is suitable for local development, testing, and moderate production use. The system can scale further by improving:

- asynchronous evaluation jobs,
- caching for frequently used prompts and embeddings,
- better storage for session artifacts,
- deployment hardening for enterprise environments.

## Contribution notes

This repository is intended to be modular and readable. Most changes should focus on improving the user experience, documentation quality, or maintainability without altering the core interview pipeline.
