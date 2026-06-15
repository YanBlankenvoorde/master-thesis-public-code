from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .content import ContentLibrary, SkillDocument
from .models import ChatMessage, ChatModel, DemoChatModel, ModelRequest
from .retrieval import KnowledgeMatch, KnowledgeRetriever, SkillRouter
from .store import ContentProposal


DEMO_PROMPTS = (
    "What makes JADS different from a conventional university department?",
    "Draft an email to my professor asking for feedback on a thesis chapter.",
    "Draft a Canvas announcement reminding students about a project deadline.",
    "How does the JADS master's programme combine data science and entrepreneurship?",
)


@dataclass(frozen=True)
class SourceReference:
    number: int
    title: str
    section: str
    source_label: str
    excerpt: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    source_label: str
    description: str


@dataclass(frozen=True)
class UsageMetrics:
    requests: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class ChatResult:
    answer: str
    skill_title: str
    skill_source: str
    model_name: str
    sources: tuple[SourceReference, ...]
    tool_calls: tuple[ToolCall, ...]
    usage: UsageMetrics
    content_proposal: ContentProposal | None = None


class ThesisChatService:
    def __init__(
        self,
        library: ContentLibrary,
        retriever: KnowledgeRetriever,
        skill_router: SkillRouter,
        model: ChatModel,
    ) -> None:
        self.library = library
        self.retriever = retriever
        self.skill_router = skill_router
        self.model = model

    def answer(
        self,
        prompt: str,
        history: Iterable[ChatMessage] = (),
    ) -> ChatResult:
        skill = self.skill_router.select(prompt)
        retrieval_query = " ".join(
            (
                prompt,
                " ".join(skill.retrieval_terms),
            )
        )
        matches = self.retriever.search(retrieval_query)
        request = ModelRequest(
            prompt=prompt,
            history=tuple(history),
            skill=skill,
            knowledge=matches,
            system_instructions=_system_instructions(skill),
        )
        answer = self.model.generate(request)
        sources = tuple(
            SourceReference(
                number=index,
                title=match.document.title,
                section=match.section,
                source_label=match.document.source_label,
                excerpt=match.text,
            )
            for index, match in enumerate(matches, start=1)
        )
        tool_calls = _tool_calls(skill, matches)
        usage = _estimate_usage(request, answer)
        return ChatResult(
            answer=answer,
            skill_title=skill.title,
            skill_source=skill.source_label,
            model_name=self.model.name,
            sources=sources,
            tool_calls=tool_calls,
            usage=usage,
        )


def create_chat_service(project_directory: Path) -> ThesisChatService:
    library = ContentLibrary(
        knowledge_directory=project_directory / "knowledge",
        skills_directory=project_directory / "skills",
    )
    return ThesisChatService(
        library=library,
        retriever=KnowledgeRetriever(library),
        skill_router=SkillRouter(library),
        model=DemoChatModel(),
    )


def _system_instructions(skill: SkillDocument) -> tuple[str, ...]:
    return (
        "Answer only from the supplied maintained JADS and local knowledge.",
        "Expose missing information instead of inventing an answer.",
        "Keep citations attached to claims from the maintained files.",
        *skill.instructions,
    )


def _tool_calls(
    skill: SkillDocument,
    matches: tuple[KnowledgeMatch, ...],
) -> tuple[ToolCall, ...]:
    calls = [
        ToolCall(
            name="read_knowledge_index",
            source_label="knowledge/index.md",
            description="Read the knowledge index",
        ),
        ToolCall(
            name="read_skill",
            source_label=skill.source_label,
            description="Read the selected answering skill",
        ),
    ]
    seen_sources: set[str] = set()
    for match in matches:
        source_label = match.document.source_label
        if source_label in seen_sources:
            continue
        seen_sources.add(source_label)
        calls.append(
            ToolCall(
                name="read_knowledge_page",
                source_label=source_label,
                description="Read a relevant knowledge page",
            )
        )
    return tuple(calls)


def _estimate_usage(request: ModelRequest, answer: str) -> UsageMetrics:
    input_text = "\n".join(
        (
            request.prompt,
            *(message.content for message in request.history),
            *request.system_instructions,
            *(match.text for match in request.knowledge),
        )
    )
    input_tokens = _estimated_tokens(input_text)
    output_tokens = _estimated_tokens(answer)
    return UsageMetrics(
        requests=1,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=0,
        total_tokens=input_tokens + output_tokens,
    )


def _estimated_tokens(value: str) -> int:
    return max(1, (len(value) + 3) // 4)
