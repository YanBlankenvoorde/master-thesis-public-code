from dataclasses import dataclass
from typing import Protocol
import re

from .content import SkillDocument
from .retrieval import KnowledgeMatch


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ModelRequest:
    prompt: str
    history: tuple[ChatMessage, ...]
    skill: SkillDocument
    knowledge: tuple[KnowledgeMatch, ...]
    system_instructions: tuple[str, ...]


class ChatModel(Protocol):
    name: str

    def generate(self, request: ModelRequest) -> str:
        ...


class DemoChatModel:
    name = "Deterministic demo model"

    def generate(self, request: ModelRequest) -> str:
        if not request.knowledge:
            return (
                "I do not have the answer to that in the current example "
                "knowledge base. The demo only answers from files in `knowledge/`."
            )

        excerpts: list[str] = []
        for match in request.knowledge:
            excerpt = _excerpt(match.text)
            if excerpt:
                excerpts.append(excerpt)
        if not excerpts:
            return (
                "I found a relevant source, but it does not contain enough text "
                "to construct a useful demo answer."
            )

        style = request.skill.response_style
        if style == "evidence_summary":
            bullets = "\n".join(
                f"- {excerpt} [{index}]"
                for index, excerpt in enumerate(excerpts[:3], start=1)
            )
            return (
                "**What the example evidence shows**\n\n"
                f"{bullets}\n\n"
                "The important qualification is that these results come from a "
                "small proof of concept, not an organization-wide deployment."
            )

        if style == "comparison":
            first = excerpts[0]
            second = excerpts[1] if len(excerpts) > 1 else excerpts[0]
            return (
                f"**The distinction:** {first} [1]\n\n"
                f"**Why it matters:** {second} "
                f"[{2 if len(excerpts) > 1 else 1}]"
            )

        if style == "boundary_summary":
            first = excerpts[0]
            second = excerpts[1] if len(excerpts) > 1 else excerpts[0]
            return (
                f"**The boundary:** {first} [1]\n\n"
                f"**What remains human:** {second} "
                f"[{2 if len(excerpts) > 1 else 1}]"
            )

        if style == "plain_language":
            answer = f"{excerpts[0]} [1]"
            if len(excerpts) > 1:
                answer += f"\n\n**In practical terms:** {excerpts[1]} [2]"
            return answer

        return "\n\n".join(
            f"{excerpt} [{index}]"
            for index, excerpt in enumerate(excerpts[:2], start=1)
        )


def _excerpt(markdown: str, limit: int = 360) -> str:
    text = re.sub(r"^\s*[-*+]\s+", "", markdown, flags=re.MULTILINE)
    text = re.sub(r"[`*_#>]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", text)
    excerpt = " ".join(sentences[:2]).strip()
    if len(excerpt) <= limit:
        return excerpt
    return f"{excerpt[:limit].rsplit(' ', 1)[0]}..."
