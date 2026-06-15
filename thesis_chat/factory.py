from pathlib import Path
from typing import Any
import os

from mistralai.client import Mistral

from .mistral_agent import MistralThesisAgent
from .settings import MistralSettings
from .store import MaintainedContentStore


def create_mistral_chat_service(
    project_directory: Path,
    settings: MistralSettings,
    client: Any | None = None,
    state_directory: Path | None = None,
) -> MistralThesisAgent:
    content_directory = state_directory or Path(
        os.environ.get(
            "THESIS_CONTENT_DIRECTORY",
            project_directory / ".thesis_chat_data",
        )
    )
    store = MaintainedContentStore(
        baseline_knowledge_directory=project_directory / "knowledge",
        baseline_skills_directory=project_directory / "skills",
        state_directory=content_directory,
    )
    return MistralThesisAgent(
        store=store,
        client=client or Mistral(api_key=settings.api_key),
        model=settings.model,
    )
