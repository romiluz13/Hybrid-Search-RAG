"""Settings, read from the environment or a `.env` file."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_URI = "mongodb://127.0.0.1:27018/?directConnection=true"


class Settings(BaseSettings):
    """Every setting has a working default except the keys."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True, hide_input_in_errors=True
    )

    mongodb_uri: SecretStr = SecretStr(LOCAL_URI)
    mongodb_database: str = "hybridrag"
    workspace: str = "default"

    # "auto": MongoDB creates and updates the embeddings. "client": this library does.
    embedding: Literal["auto", "client"] = "auto"
    embedding_model: str | None = None
    voyage_api_key: SecretStr | None = None
    voyage_base_url: str | None = None

    # Metadata fields you can filter on. They become part of both search indexes.
    filter_fields: str = ""
    text_analyzer: str = "lucene.english"
    vector_weight: float = Field(default=0.9, ge=0, le=1)
    rerank: Literal["off", "api", "native"] = "off"
    rerank_model: str = "rerank-3"

    llm_provider: Literal["anthropic", "openai"] | None = None
    llm_model: str | None = None
    llm_reasoning_effort: str | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    # Extract relations with the LLM while ingesting. Costs one model call per new chunk.
    graph: bool = False

    # Automated embedding cuts a text after 32,000 tokens. At most one token per character always fits.
    chunk_chars: int = Field(default=2000, ge=200, le=30_000)
    ready_timeout: float = 120.0
    message_ttl_days: int | None = Field(default=None, ge=1)

    # REST API: one key, or a JSON object of {"key": {"field": "value"}} that binds a key to a scope.
    hybridrag_api_key: SecretStr | None = None
    hybridrag_api_keys: SecretStr | None = None

    @field_validator("mongodb_uri")
    @classmethod
    def _uri(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("MONGODB_URI must start with mongodb:// or mongodb+srv://")
        return value

    @property
    def filterable(self) -> tuple[str, ...]:
        return tuple(f.strip() for f in self.filter_fields.split(",") if f.strip())

    @property
    def model(self) -> str:
        return self.embedding_model or (
            "voyage-4-large" if self.embedding == "auto" else "voyage-context-4"
        )
