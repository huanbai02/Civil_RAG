"""Configuration loading helpers for civil_code_rag.

This configuration module is responsible for merging YAML files and environment
variables into a typed Settings object. It does not create application objects,
open vector stores, or call model APIs.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import os

import yaml
from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "default.yaml"
DOTENV_PATH = PROJECT_ROOT / ".env"


class ProjectSettings(BaseModel):
    """Static project metadata used in docs, logs, and UI labels."""

    name: str = "civil_code_rag"
    title_zh: str
    title_en: str
    root_dir: str = "."


class PathSettings(BaseModel):
    """Relative project paths for data, outputs, and generated artifacts."""

    docs_dir: str = "docs"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    evaluation_dir: str = "data/evaluation"
    vectorstore_dir: str = "outputs/vectorstore"
    predictions_dir: str = "outputs/predictions"
    evaluation_results_dir: str = "outputs/evaluation_results"
    qualitative_cases_dir: str = "outputs/qualitative_cases"


class PreprocessSettings(BaseModel):
    """Input and output paths for Civil Code preprocessing."""

    source_docx: str
    source_pdf: str
    output_json: str
    output_csv: str


class RetrievalSettings(BaseModel):
    """Embedding and vector-store settings for article retrieval."""

    top_k: int = 5
    vectorstore_type: str = "faiss"
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    normalize_embeddings: bool = True
    score_threshold: Optional[float] = None


class LLMSettings(BaseModel):
    """Non-secret LLM client settings plus the environment key name for secrets."""

    provider: str = "openai-compatible"
    model_name: str = ""
    base_url: str = ""
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_seconds: int = 60


class RAGSettings(BaseModel):
    """Prompt and answer-format settings used by RAG strategies."""

    strategy: str = "structured_rag"
    answer_language: str = "zh"
    include_disclaimer: bool = True
    max_context_articles: int = 5
    max_article_chars: int = 1200
    prompt_version: str = "v1"


class EvaluationSettings(BaseModel):
    """Evaluation input and output locations for later pipeline stages."""

    sample_size: int = 10
    eval_questions_path: str = "data/evaluation/eval_questions.json"
    output_dir: str = "outputs/evaluation_results"
    qualitative_dir: str = "outputs/qualitative_cases"


class AppSettings(BaseModel):
    """Simple demo application host and port settings."""

    host: str = "0.0.0.0"
    port: int = 7860
    share: bool = False
    debug: bool = False


class LoggingSettings(BaseModel):
    """Logging settings shared by command-line and later demo code."""

    model_config = ConfigDict(populate_by_name=True)

    level: str = "INFO"
    json_output: bool = Field(default=False, alias="json")


class Settings(BaseModel):
    """Root typed settings object consumed by project modules."""

    model_config = ConfigDict(extra="ignore")

    project: ProjectSettings
    paths: PathSettings
    preprocess: PreprocessSettings
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    app: AppSettings = Field(default_factory=AppSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a project-relative path against the repository root."""
        return (PROJECT_ROOT / relative_path).resolve()


class SettingsLoader:
    """Load and merge YAML config files with local environment overrides."""

    def __init__(self, config_name: Optional[str] = None) -> None:
        """Create a loader for a named config overlay.

        Args:
            config_name: Optional config overlay name, such as ``dev`` or ``lab``.
                When omitted, ``CIVIL_CODE_RAG_CONFIG_NAME`` or ``default`` is used.
        """
        load_dotenv_file(DOTENV_PATH)
        self.config_name = config_name or os.getenv("CIVIL_CODE_RAG_CONFIG_NAME", "default")

    def load(self) -> Settings:
        """Read YAML files, apply environment overrides, and validate settings."""
        merged: Dict[str, Any] = {}
        merged = self._deep_merge(merged, self._read_yaml(DEFAULT_CONFIG_PATH))
        if self.config_name != "default":
            config_path = CONFIGS_DIR / f"{self.config_name}.yaml"
            if config_path.exists():
                merged = self._deep_merge(merged, self._read_yaml(config_path))
        merged = self._apply_env_overrides(merged)
        return Settings.model_validate(merged)

    def _read_yaml(self, path: Path) -> Dict[str, Any]:
        """Read one YAML mapping file, returning an empty mapping if absent."""
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a mapping: {path}")
        return data

    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge ``override`` into ``base`` without mutating inputs."""
        result = dict(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _apply_env_overrides(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Apply supported environment variables to the merged config mapping.

        Both project-prefixed names and shorter local names are supported because
        the user's `.env` currently uses `LLM_*` variables. Secrets themselves are
        never stored in Settings; only the variable name is stored.
        """
        env_map = {
            ("llm", "provider"): first_env("CIVIL_CODE_RAG_LLM_PROVIDER", "LLM_PROVIDER"),
            ("llm", "base_url"): first_env("CIVIL_CODE_RAG_API_BASE_URL", "LLM_BASE_URL"),
            ("llm", "api_key_env"): first_env("CIVIL_CODE_RAG_API_KEY_ENV"),
            ("llm", "model_name"): first_env("CIVIL_CODE_RAG_MODEL_NAME", "LLM_MODEL_NAME"),
            ("app", "host"): os.getenv("CIVIL_CODE_RAG_APP_HOST"),
            ("app", "port"): os.getenv("CIVIL_CODE_RAG_APP_PORT"),
        }
        if os.getenv("LLM_API_KEY") and not os.getenv("CIVIL_CODE_RAG_API_KEY_ENV"):
            env_map[("llm", "api_key_env")] = "LLM_API_KEY"
        for (section, key), value in env_map.items():
            if value is None or value == "":
                continue
            cfg.setdefault(section, {})
            cfg[section][key] = int(value) if key == "port" else value
        return cfg


def first_env(*names: str) -> Optional[str]:
    """Return the first non-empty environment variable value from ``names``."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def load_dotenv_file(path: Path = DOTENV_PATH) -> None:
    """Load simple KEY=VALUE pairs from .env into process environment.

    Existing environment variables are not overwritten. This keeps explicit shell
    variables higher priority while allowing local development through `.env`.
    """
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@lru_cache(maxsize=1)
def get_settings(config_name: Optional[str] = None) -> Settings:
    """Return cached project settings for the current process."""
    return SettingsLoader(config_name=config_name).load()


settings = get_settings()
