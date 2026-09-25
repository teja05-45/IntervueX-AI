import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv


# Load environment variables from .env at import time so that
# GROQ_API_KEY, LLM_MODEL, etc. are available everywhere.
load_dotenv()


LLMProvider = Literal["groq", "ollama"]


@dataclass
class LLMConfig:
    # Hosted Groq by default; "ollama" targets a local OpenAI-compatible server.
    provider: str = os.getenv("LLM_PROVIDER", "groq")
    # Default to a widely-available Groq model; can be overridden via env.
    model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    # Set after dataclass definition; see _coerce_temperature below.
    temperature: float = 0.2
    # Seconds before a chat completion request is aborted.
    timeout: float = float(os.getenv("LLM_TIMEOUT", "30"))
    # Base URL for the Ollama server when provider is "ollama".
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class EmbeddingConfig:
    model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


@dataclass
class VectorStoreConfig:
    persist_directory: str = os.getenv(
        "VECTOR_STORE_DIR", "vector_store/chroma_db"
    )
    collection_name: str = os.getenv("VECTOR_COLLECTION_NAME", "interview_questions")


@dataclass
class AudioConfig:
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")


@dataclass
class CodingRoundConfig:
    question_files: list[str] = field(
        default_factory=lambda: [
            p.strip()
            for p in os.getenv(
                "CODING_QUESTION_FILES",
                "data/sde 2.pdf;"
                "data/FOOMO_Fresher_Medium_Coding_Round.pdf",
            ).split(";")
            if p.strip()
        ]
    )


def _coerce_temperature(raw: str | None) -> float:
    """Keep LLM temperature in the [0, 2] range supported by providers."""
    try:
        temperature = float(raw if raw is not None else "0.2")
    except (TypeError, ValueError):
        return 0.2
    return max(0.0, min(2.0, temperature))


llm_config = LLMConfig(temperature=_coerce_temperature(os.getenv("LLM_TEMPERATURE")))
embedding_config = EmbeddingConfig()
vector_store_config = VectorStoreConfig()
audio_config = AudioConfig()
coding_round_config = CodingRoundConfig()

