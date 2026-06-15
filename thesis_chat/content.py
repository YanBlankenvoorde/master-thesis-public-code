from dataclasses import dataclass
from pathlib import Path
import re


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
LIST_PREFIX_PATTERN = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
METADATA_HEADINGS = {"Summary", "Keywords", "Sources"}


@dataclass(frozen=True)
class KnowledgeDocument:
    identifier: str
    title: str
    summary: str
    keywords: tuple[str, ...]
    sections: tuple[tuple[str, str], ...]
    path: Path

    @property
    def source_label(self) -> str:
        return f"knowledge/{self.path.name}"


@dataclass(frozen=True)
class SkillDocument:
    identifier: str
    title: str
    description: str
    triggers: tuple[str, ...]
    retrieval_terms: tuple[str, ...]
    response_style: str
    instructions: tuple[str, ...]
    is_default: bool
    path: Path

    @property
    def source_label(self) -> str:
        return f"skills/{self.path.name}"


class ContentLibrary:
    def __init__(self, knowledge_directory: Path, skills_directory: Path) -> None:
        self.knowledge_directory = knowledge_directory
        self.skills_directory = skills_directory
        self.knowledge = tuple(
            self._load_knowledge(path)
            for path in sorted(knowledge_directory.glob("*.md"))
        )
        self.skills = tuple(
            self._load_skill(path)
            for path in sorted(skills_directory.glob("*.md"))
        )

        if not self.knowledge:
            raise ValueError(f"No knowledge files found in {knowledge_directory}.")
        if not self.skills:
            raise ValueError(f"No skill files found in {skills_directory}.")
        if sum(skill.is_default for skill in self.skills) != 1:
            raise ValueError("Exactly one skill must contain '## Default' with 'yes'.")

    @property
    def default_skill(self) -> SkillDocument:
        return next(skill for skill in self.skills if skill.is_default)

    @property
    def knowledge_index(self) -> KnowledgeDocument:
        try:
            return next(
                document
                for document in self.knowledge
                if document.identifier == "index"
            )
        except StopIteration as exc:
            raise ValueError("knowledge/index.md is required.") from exc

    def knowledge_document(self, source_label: str) -> KnowledgeDocument:
        try:
            return next(
                document
                for document in self.knowledge
                if document.source_label == source_label
            )
        except StopIteration as exc:
            raise KeyError(source_label) from exc

    def skill_document(self, source_label: str) -> SkillDocument:
        try:
            return next(
                skill
                for skill in self.skills
                if skill.source_label == source_label
            )
        except StopIteration as exc:
            raise KeyError(source_label) from exc

    def source_title(self, source_label: str) -> str:
        if source_label.startswith("knowledge/"):
            return self.knowledge_document(source_label).title
        if source_label.startswith("skills/"):
            return self.skill_document(source_label).title
        raise KeyError(source_label)

    def source_text(self, source_label: str) -> str:
        if source_label.startswith("knowledge/"):
            path = self.knowledge_document(source_label).path
        elif source_label.startswith("skills/"):
            path = self.skill_document(source_label).path
        else:
            raise KeyError(source_label)
        return path.read_text(encoding="utf-8")

    def knowledge_index_links(self) -> tuple[tuple[str, str], ...]:
        links: list[tuple[str, str]] = []
        for label, target in MARKDOWN_LINK_PATTERN.findall(
            self.source_text(self.knowledge_index.source_label)
        ):
            target_path = Path(target)
            if (
                target_path.name != target
                or target_path.suffix.lower() != ".md"
            ):
                continue
            source_label = f"knowledge/{target_path.name}"
            try:
                self.knowledge_document(source_label)
            except KeyError:
                continue
            links.append((label.strip(), source_label))
        return tuple(links)

    def _load_knowledge(self, path: Path) -> KnowledgeDocument:
        return knowledge_document_from_markdown(
            path,
            path.read_text(encoding="utf-8"),
        )

    def _load_skill(self, path: Path) -> SkillDocument:
        return skill_document_from_markdown(
            path,
            path.read_text(encoding="utf-8"),
        )


def knowledge_document_from_markdown(
    path: Path,
    markdown: str,
) -> KnowledgeDocument:
    title, sections = _parse_markdown(path, markdown)
    summary = sections.get("Summary", "").strip()
    if not summary:
        raise ValueError(f"{path} must contain a non-empty '## Summary' section.")

    keywords = _split_values(sections.get("Keywords", ""))
    content_sections = tuple(
        (heading, body)
        for heading, body in sections.items()
        if heading not in METADATA_HEADINGS and body.strip()
    )
    if not content_sections:
        raise ValueError(f"{path} must contain at least one content section.")

    return KnowledgeDocument(
        identifier=path.stem,
        title=title,
        summary=summary,
        keywords=keywords,
        sections=content_sections,
        path=path,
    )


def skill_document_from_markdown(
    path: Path,
    markdown: str,
) -> SkillDocument:
    title, sections = _parse_markdown(path, markdown)
    description = sections.get("Purpose", "").strip()
    triggers = _split_values(sections.get("Use when", ""))
    retrieval_terms = _split_values(sections.get("Retrieve", ""))
    response_style = sections.get("Response style", "").strip()
    instructions = _split_instructions(sections.get("Instructions", ""))
    is_default = sections.get("Default", "").strip().lower() == "yes"

    missing = [
        name
        for name, value in (
            ("Purpose", description),
            ("Use when", triggers),
            ("Response style", response_style),
            ("Instructions", instructions),
        )
        if not value
    ]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{path} has empty required sections: {joined}.")

    return SkillDocument(
        identifier=path.stem,
        title=title,
        description=description,
        triggers=triggers,
        retrieval_terms=retrieval_terms,
        response_style=response_style,
        instructions=instructions,
        is_default=is_default,
        path=path,
    )


def _parse_markdown(
    path: Path,
    markdown: str,
) -> tuple[str, dict[str, str]]:
    title = ""
    current_heading = ""
    section_lines: dict[str, list[str]] = {}

    for line in markdown.splitlines():
        heading_match = HEADING_PATTERN.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()
            if level == 1 and not title:
                title = heading
                continue
            if level == 2:
                current_heading = heading
                section_lines.setdefault(current_heading, [])
                continue

        if current_heading:
            section_lines[current_heading].append(line)

    if not title:
        raise ValueError(f"{path} must start with a level-one Markdown heading.")

    sections = {
        heading: "\n".join(lines).strip()
        for heading, lines in section_lines.items()
    }
    return title, sections


def _split_values(value: str) -> tuple[str, ...]:
    values: list[str] = []
    for line in value.splitlines():
        clean_line = LIST_PREFIX_PATTERN.sub("", line).strip()
        if not clean_line:
            continue
        values.extend(part.strip() for part in clean_line.split(",") if part.strip())
    return tuple(values)


def _split_instructions(value: str) -> tuple[str, ...]:
    return tuple(
        clean_line
        for line in value.splitlines()
        if (clean_line := LIST_PREFIX_PATTERN.sub("", line).strip())
    )
