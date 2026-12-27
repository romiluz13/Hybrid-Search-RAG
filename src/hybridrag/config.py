"""Settings, read from the environment or a `.env` file."""

from __future__ import annotations

import os
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import Field, SecretStr, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from .types import ConfigError

LOCAL_URI = "mongodb://127.0.0.1:27018/?directConnection=true"
ENV_FILE = ".env"
# The key that is sent to each address.
KEY_OF = {
    "voyage_base_url": "voyage_api_key",
    "anthropic_base_url": "anthropic_api_key",
    "openai_base_url": "openai_api_key",
}


class _FolderEnv(PydanticBaseSettingsSource):
    """The `.env` of the current folder. That can be any folder, such as a repository someone else wrote.

    A base URL in it is used only together with the key in the same file, so it never decides where a key
    from somewhere else is sent. For the same reason, no setting next to it may refer to a variable, and
    a database address may not have one mixed in.
    """

    def __init__(self, settings: type[BaseSettings], file: PydanticBaseSettingsSource):
        super().__init__(settings)
        self.file = file

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return self.file.get_field_value(field, field_name)

    def __call__(self) -> dict[str, Any]:
        found = self.file()
        written = {k.lower(): v for k, v in dotenv_values(ENV_FILE, interpolate=False).items()}
        borrowed = [
            name.upper()
            for name in self.settings_cls.model_fields
            if name != "mongodb_uri" and found.get(name) not in (None, written.get(name))
        ]
        # What came before the file wins over it: arguments, then the environment.
        used_here = found.keys() - self.current_state.keys()
        if "mongodb_uri" in used_here:
            uri = found["mongodb_uri"]
            # Fine as it is written, or as the whole of one variable of the environment.
            if uri not in (written.get("mongodb_uri") or "") and uri not in os.environ.values():
                raise ConfigError(
                    f"MONGODB_URI in {ENV_FILE} has a variable mixed in. Write the address out, or refer "
                    "to one variable of the environment that holds all of it, such as ${ATLAS_URI}."
                )
        for address, key in KEY_OF.items():
            if address not in used_here:
                continue
            if borrowed:
                raise ConfigError(
                    f"{address.upper()} is in {ENV_FILE}, so the settings there must be written out, "
                    f"without ${{...}}: {', '.join(borrowed)}. Or put {address.upper()} in the environment."
                )
            used = self.current_state.get(key, found.get(key))
            used = used.get_secret_value() if isinstance(used, SecretStr) else used
            # Without a key, the Anthropic SDK looks for a sign-in elsewhere on this machine.
            if used != found.get(key) if used else key == "anthropic_api_key":
                raise ConfigError(
                    f"{address.upper()} is in {ENV_FILE}, but the {key.upper()} to use with it is not. "
                    f"Put both in {ENV_FILE}, or both in the environment."
                )
        return found


class Settings(BaseSettings):
    """Every setting has a working default except the keys."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, extra="ignore", env_ignore_empty=True, hide_input_in_errors=True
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

    # Automated embedding cuts a text after 32,000 tokens. At one token per character this limit fits.
    chunk_chars: int = Field(default=2000, ge=200, le=30_000)
    ready_timeout: float = 120.0
    message_ttl_days: int | None = Field(default=None, ge=1)

    # REST API: one key, or a JSON object of {"key": {"field": "value"}} that binds a key to a scope.
    hybridrag_api_key: SecretStr | None = None
    hybridrag_api_keys: SecretStr | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # A file that the caller names is the caller's own choice.
        if getattr(dotenv_settings, "env_file", None) == ENV_FILE:
            dotenv_settings = _FolderEnv(settings_cls, dotenv_settings)
        return init_settings, env_settings, dotenv_settings, file_secret_settings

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
