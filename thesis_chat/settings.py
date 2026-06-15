from collections.abc import Mapping
from dataclasses import dataclass
import os


DEFAULT_MISTRAL_MODEL = "mistral-medium-3-5"


class ConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MistralSettings:
    api_key: str
    model: str

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] = os.environ,
    ) -> "MistralSettings":
        api_key = environment.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError("MISTRAL_API_KEY is not configured.")

        model = environment.get(
            "MISTRAL_MODEL",
            DEFAULT_MISTRAL_MODEL,
        ).strip()
        if not model:
            raise ConfigurationError("MISTRAL_MODEL cannot be empty.")

        return cls(api_key=api_key, model=model)
