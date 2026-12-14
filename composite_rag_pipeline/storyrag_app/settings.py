"""Runtime configuration, read once from environment variables (see storyrag_app/README.md)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

PIPELINE_ROOT = Path(__file__).resolve().parents[1]  # composite_rag_pipeline/

DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "ollama": "qwen2.5:14b-instruct", "none": "dry-run"}


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    v = os.getenv(name)
    return default if v in (None, "") else int(v)


@dataclass(frozen=True)
class ModelChoice:
    """One LLM a visitor may pick. The id is `provider:model` (split on the first colon, as Ollama tags contain colons)."""

    provider: str
    model: str

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def label(self) -> str:
        names = {"gemini": "Gemini", "ollama": "Ollama"}
        return "Dry run (no LLM)" if self.provider == "none" else f"{names[self.provider]} ({self.model})"

    @classmethod
    def parse(cls, spec: str) -> "ModelChoice":
        provider, _, model = spec.strip().partition(":")
        provider = provider.lower()
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"Unknown provider in model spec {spec!r}; use gemini:, ollama: or none:")
        return cls(provider, model or DEFAULT_MODELS[provider])


@dataclass
class Settings:
    pipeline_root: Path = PIPELINE_ROOT
    stories_dir: Path = PIPELINE_ROOT / "runs" / "app"
    kg_files: List[Path] = field(default_factory=lambda: [PIPELINE_ROOT / "data" / "liveaid_instances_master.ttl"])

    default_model: ModelChoice = ModelChoice("gemini", DEFAULT_MODELS["gemini"])
    extra_models: List[ModelChoice] = field(default_factory=list)
    discover_ollama: bool = False      # list every local Ollama model (dev machines)
    ollama_url: str = "http://localhost:11434"
    enable_dry_run: bool = False       # offer the no-LLM option in the UI/API
    allow_llm_prosody: bool = False    # one extra LLM call per beat, so off by default

    workers: int = 1                   # stories written at the same time
    max_queue: int = 20                # waiting stories before new requests get 503
    rate_limit_per_hour: int = 12      # new stories per client per hour; 0 disables
    trust_proxy_headers: bool = False  # use X-Forwarded-For for the client address behind a reverse proxy
    list_recent: bool = True           # show everyone's recent stories in the gallery

    root_path: str = ""                # e.g. /storyrag when served under a sub-path
    featured_file: Optional[Path] = None

    @property
    def featured_path(self) -> Path:
        return self.featured_file or (self.stories_dir / "featured.json")

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        if os.getenv("STORYRAG_STORIES_DIR"):
            s.stories_dir = Path(os.environ["STORYRAG_STORIES_DIR"]).expanduser().resolve()
        if os.getenv("STORYRAG_KG_FILES"):
            s.kg_files = [Path(p).expanduser().resolve() for p in os.environ["STORYRAG_KG_FILES"].split(",") if p.strip()]
        provider = os.getenv("STORYRAG_LLM_PROVIDER", "gemini").strip().lower()
        s.default_model = ModelChoice.parse(f"{provider}:{os.getenv('STORYRAG_LLM_MODEL', '')}")
        s.extra_models = [ModelChoice.parse(x) for x in os.getenv("STORYRAG_EXTRA_MODELS", "").split(",") if x.strip()]
        s.discover_ollama = _bool("STORYRAG_DISCOVER_OLLAMA", False)
        s.ollama_url = os.getenv("OLLAMA_HOST", s.ollama_url).rstrip("/")
        if not s.ollama_url.startswith("http"):
            s.ollama_url = f"http://{s.ollama_url}"
        s.enable_dry_run = _bool("STORYRAG_ENABLE_DRY_RUN", provider == "none")
        s.allow_llm_prosody = _bool("STORYRAG_ALLOW_LLM_PROSODY", False)
        s.workers = max(1, _int("STORYRAG_WORKERS", s.workers))
        s.max_queue = max(1, _int("STORYRAG_MAX_QUEUE", s.max_queue))
        s.rate_limit_per_hour = max(0, _int("STORYRAG_RATE_LIMIT_PER_HOUR", s.rate_limit_per_hour))
        s.trust_proxy_headers = _bool("STORYRAG_TRUST_PROXY", False)
        s.list_recent = _bool("STORYRAG_LIST_RECENT", True)
        s.root_path = os.getenv("STORYRAG_ROOT_PATH", "").rstrip("/")
        if os.getenv("STORYRAG_FEATURED_FILE"):
            s.featured_file = Path(os.environ["STORYRAG_FEATURED_FILE"]).expanduser().resolve()
        return s

    def llm_ready(self, choice: ModelChoice) -> Optional[str]:
        """None when the model can be called; otherwise a short reason."""
        if choice.provider == "gemini" and not os.getenv("GOOGLE_API_KEY"):
            return "GOOGLE_API_KEY is not set on the server"
        return None
