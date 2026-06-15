from dataclasses import dataclass
import re

from .content import ContentLibrary, KnowledgeDocument, SkillDocument


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "not",
    "of",
    "on",
    "or",
    "please",
    "question",
    "research",
    "should",
    "system",
    "tell",
    "that",
    "the",
    "thesis",
    "this",
    "to",
    "was",
    "what",
    "when",
    "why",
    "with",
    "would",
    "you",
}


@dataclass(frozen=True)
class KnowledgeMatch:
    document: KnowledgeDocument
    section: str
    text: str
    score: float


class KnowledgeRetriever:
    def __init__(self, library: ContentLibrary) -> None:
        self.library = library

    def search(self, query: str, limit: int = 3) -> tuple[KnowledgeMatch, ...]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return ()

        matches: list[KnowledgeMatch] = []
        for document in self.library.knowledge:
            if document.identifier == "index":
                continue

            title_tokens = _tokens(document.title)
            summary_tokens = _tokens(document.summary)
            keyword_tokens = _tokens(" ".join(document.keywords))
            document_score = (
                5 * len(query_tokens & title_tokens)
                + 4 * len(query_tokens & keyword_tokens)
                + 2 * len(query_tokens & summary_tokens)
            )
            document_matches: list[KnowledgeMatch] = []

            for section, text in document.sections:
                section_tokens = _tokens(section)
                body_tokens = _tokens(text)
                section_score = (
                    3 * len(query_tokens & section_tokens)
                    + len(query_tokens & body_tokens)
                )
                if section_score:
                    document_matches.append(
                        KnowledgeMatch(
                            document=document,
                            section=section,
                            text=text,
                            score=float(section_score + document_score * 0.25),
                        )
                    )

            if document_matches:
                matches.extend(document_matches)
            elif document_score:
                matches.append(
                    KnowledgeMatch(
                        document=document,
                        section="Summary",
                        text=document.summary,
                        score=float(document_score),
                    )
                )

        matches.sort(
            key=lambda match: (
                -match.score,
                match.document.source_label,
                match.section,
            )
        )
        return tuple(matches[:limit])


class SkillRouter:
    def __init__(self, library: ContentLibrary) -> None:
        self.library = library

    def select(self, prompt: str) -> SkillDocument:
        normalized_prompt = " ".join(TOKEN_PATTERN.findall(prompt.lower()))
        prompt_tokens = _tokens(prompt)
        maintenance_skill = self._maintenance_skill(normalized_prompt)
        if maintenance_skill is not None:
            return maintenance_skill

        candidates: list[tuple[float, SkillDocument]] = []

        for skill in self.library.skills:
            score = 0.0
            for trigger in skill.triggers:
                normalized_trigger = " ".join(TOKEN_PATTERN.findall(trigger.lower()))
                if normalized_trigger and normalized_trigger in normalized_prompt:
                    score += 8.0
                score += 2.0 * len(prompt_tokens & _tokens(trigger))

            score += len(prompt_tokens & _tokens(skill.title))
            score += len(prompt_tokens & _tokens(skill.description))
            if score:
                candidates.append((score, skill))

        if not candidates:
            return self.library.default_skill

        candidates.sort(key=lambda item: (-item[0], item[1].identifier))
        return candidates[0][1]

    def _maintenance_skill(
        self,
        normalized_prompt: str,
    ) -> SkillDocument | None:
        for skill in self.library.skills:
            if skill.response_style != "change_confirmation":
                continue
            for trigger in skill.triggers:
                normalized_trigger = " ".join(
                    TOKEN_PATTERN.findall(trigger.lower())
                )
                if (
                    normalized_trigger
                    and normalized_trigger in normalized_prompt
                ):
                    return skill
        return None


def _tokens(value: str) -> set[str]:
    return {
        _normalize_token(token)
        for token in TOKEN_PATTERN.findall(value.lower())
        if token not in STOP_WORDS
    }


def _normalize_token(token: str) -> str:
    if len(token) > 5 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token
