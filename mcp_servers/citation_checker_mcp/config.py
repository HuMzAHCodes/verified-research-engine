"""citation-checker-mcp's own settings.

CONCEPT: claim-verification, decision 1 (D-70, D-31). The server runs on its
own and reads only what it needs: where to listen, which vendor and model
check claims, that vendor's key, and the rate. It never imports the
project's settings.py, so it never holds the Tavily or LangSmith keys; the
model key is the one secret its job needs.

The variable names for the keys are the project's own (GOOGLE_API_KEY, ...),
read from the same .env, so one key file serves the graph and the server.

Read when the server starts (load_citation_checker_config); tests build
their own config instead.
"""

from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The vendors the project has set up (the graph's VRE_CHAT_PROVIDER, D-66),
# by LangChain's names. Repeated here because the server does not import
# settings.py.
CheckerProvider = Literal["google_genai", "groq", "mistralai"]

API_KEY_SETTING_BY_PROVIDER: dict[str, str] = {
    "google_genai": "google_api_key",
    "groq": "groq_api_key",
    "mistralai": "mistral_api_key",
}


class CitationCheckerConfig(BaseSettings):
    """Settings for citation-checker-mcp, from the environment or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Listen on this machine only, on the port after pdf-parser-mcp's (D-71).
    citation_checker_mcp_host: str = "127.0.0.1"
    citation_checker_mcp_port: int = Field(default=8767, ge=1024, le=65535)

    # Decision 3 (D-72): the writer's model, so the two daily quotas fill
    # evenly; 80% of its 15 requests a minute. The writer and the critic never
    # run at the same time within a run, so both may use the full share while
    # one job runs at a time.
    citation_checker_provider: CheckerProvider = "google_genai"
    citation_checker_model: str = "gemini-3.1-flash-lite"
    citation_checker_rps: float = Field(default=0.2, gt=0)

    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    mistral_api_key: SecretStr | None = None

    @field_validator("google_api_key", "groq_api_key", "mistral_api_key", mode="before")
    @classmethod
    def blank_key_is_absent(cls, api_key: object) -> object:
        """An empty key counts as absent, like a missing line (as in settings.py)."""
        if isinstance(api_key, str) and not api_key.strip():
            return None
        return api_key

    @model_validator(mode="after")
    def require_the_chosen_vendors_key(self) -> "CitationCheckerConfig":
        """The chosen vendor's key must be set, so the server fails at start-up, not per claim."""
        key_setting = API_KEY_SETTING_BY_PROVIDER[self.citation_checker_provider]
        if getattr(self, key_setting) is None:
            raise ValueError(
                f"{key_setting.upper()} is missing or empty, and "
                f"CITATION_CHECKER_PROVIDER={self.citation_checker_provider} needs it; "
                "set it in .env"
            )
        return self

    def checker_api_key(self) -> SecretStr:
        """The chosen vendor's key (require_the_chosen_vendors_key ensures it is set)."""
        key_setting = API_KEY_SETTING_BY_PROVIDER[self.citation_checker_provider]
        api_key = getattr(self, key_setting)
        if api_key is None:
            raise ValueError(f"{key_setting.upper()} is missing or empty; set it in .env")
        return api_key


def load_citation_checker_config() -> CitationCheckerConfig:
    return CitationCheckerConfig()
