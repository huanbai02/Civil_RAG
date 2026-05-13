"""Civil_RAG 的配置加载工具。

本模块负责将 YAML 配置文件和环境变量合并为类型明确的 Settings 对象。
本模块不创建应用对象、不打开向量库，也不调用模型 API。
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
    """文档、日志和 UI 标签中使用的项目静态元信息。"""

    name: str = "civil_code_rag"
    title_zh: str
    title_en: str
    root_dir: str = "."


class PathSettings(BaseModel):
    """数据、输出和生成文件使用的项目相对路径。"""

    docs_dir: str = "docs"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    evaluation_dir: str = "data/evaluation"
    vectorstore_dir: str = "outputs/vectorstore"
    predictions_dir: str = "outputs/predictions"
    evaluation_results_dir: str = "outputs/evaluation_results"
    qualitative_cases_dir: str = "outputs/qualitative_cases"


class PreprocessSettings(BaseModel):
    """民法典预处理阶段的输入和输出路径。"""

    source_docx: str
    source_pdf: str
    output_json: str
    output_csv: str


class RetrievalSettings(BaseModel):
    """法条检索使用的 embedding 和向量库配置。"""

    mode: str = "dense"
    top_k: int = 5
    vectorstore_type: str = "faiss"
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    normalize_embeddings: bool = True
    dense_candidate_k: int = 20
    bm25_candidate_k: int = 20
    fusion_method: str = "rrf"
    rrf_k: int = 60
    score_threshold: Optional[float] = None


class LLMSettings(BaseModel):
    """非敏感 LLM client 配置，以及用于读取密钥的环境变量名。"""

    provider: str = "openai-compatible"
    model_name: str = ""
    base_url: str = ""
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_seconds: int = 60


class RAGSettings(BaseModel):
    """RAG 策略使用的 prompt 和回答格式配置。"""

    strategy: str = "structured_rag"
    answer_language: str = "zh"
    include_disclaimer: bool = True
    max_context_articles: int = 5
    max_article_chars: int = 1200
    prompt_version: str = "v1"


class EvaluationSettings(BaseModel):
    """Evaluation 阶段的输入和输出位置。"""

    sample_size: int = 10
    eval_questions_path: str = "data/evaluation/eval_questions.json"
    output_dir: str = "outputs/evaluation_results"
    qualitative_dir: str = "outputs/qualitative_cases"


class AppSettings(BaseModel):
    """Gradio demo 应用的主机、端口和分享配置。"""

    host: str = "0.0.0.0"
    port: int = 7860
    share: bool = False
    debug: bool = False


class LoggingSettings(BaseModel):
    """命令行脚本和 demo 共享的日志配置。"""

    model_config = ConfigDict(populate_by_name=True)

    level: str = "INFO"
    json_output: bool = Field(default=False, alias="json")


class Settings(BaseModel):
    """项目模块统一读取的根配置对象。"""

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
        """将项目相对路径解析为基于仓库根目录的绝对路径。"""
        return (PROJECT_ROOT / relative_path).resolve()


class SettingsLoader:
    """加载并合并 YAML 配置文件和本地环境变量覆盖值。"""

    def __init__(self, config_name: Optional[str] = None) -> None:
        """创建指定配置 overlay 的加载器。

        参数：
            config_name: 可选配置 overlay 名称，例如 ``dev`` 或 ``lab``。
                省略时使用 ``CIVIL_CODE_RAG_CONFIG_NAME``，仍未设置则使用 ``default``。
        """
        load_dotenv_file(DOTENV_PATH)
        self.config_name = config_name or os.getenv("CIVIL_CODE_RAG_CONFIG_NAME", "default")

    def load(self) -> Settings:
        """读取 YAML、应用环境变量覆盖，并校验最终配置。"""
        merged: Dict[str, Any] = {}
        merged = self._deep_merge(merged, self._read_yaml(DEFAULT_CONFIG_PATH))
        if self.config_name != "default":
            config_path = CONFIGS_DIR / f"{self.config_name}.yaml"
            if config_path.exists():
                merged = self._deep_merge(merged, self._read_yaml(config_path))
        merged = self._apply_env_overrides(merged)
        return Settings.model_validate(merged)

    def _read_yaml(self, path: Path) -> Dict[str, Any]:
        """读取单个 YAML mapping 文件；文件不存在时返回空 mapping。"""
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if not isinstance(data, dict):
            raise ValueError(f"配置文件必须是 mapping：{path}")
        return data

    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """递归合并 ``override`` 到 ``base``，且不修改输入对象。"""
        result = dict(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _apply_env_overrides(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """将支持的环境变量覆盖到已合并配置中。

        同时支持项目名前缀变量和较短的本地变量名，因为当前 `.env` 常使用 `LLM_*` 变量。
        Settings 中永远只保存密钥所在的环境变量名，不保存真实密钥值。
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
    """返回 names 中第一个非空环境变量值。"""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def load_dotenv_file(path: Path = DOTENV_PATH) -> None:
    """从 .env 读取简单 KEY=VALUE 键值对并写入进程环境变量。

    已存在的环境变量不会被覆盖。这样可以保证显式 shell 环境变量优先，
    同时仍支持通过本地 `.env` 进行开发配置。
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
    """返回当前进程缓存的项目配置。"""
    return SettingsLoader(config_name=config_name).load()


settings = get_settings()
