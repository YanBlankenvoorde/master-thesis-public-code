from dataclasses import dataclass
from difflib import unified_diff

from .store import ContentProposal


@dataclass(frozen=True)
class DiffLine:
    kind: str
    text: str


def proposal_diff_lines(
    proposal: ContentProposal,
    context_lines: int = 3,
) -> tuple[DiffLine, ...]:
    lines = unified_diff(
        proposal.before_markdown.splitlines(),
        proposal.after_markdown.splitlines(),
        fromfile=f"a/{proposal.source_label}",
        tofile=f"b/{proposal.source_label}",
        n=context_lines,
        lineterm="",
    )
    return tuple(
        DiffLine(kind=_line_kind(line), text=line)
        for line in lines
    )


def _line_kind(line: str) -> str:
    if line.startswith("---") or line.startswith("+++"):
        return "header"
    if line.startswith("@@"):
        return "hunk"
    if line.startswith("-"):
        return "removed"
    if line.startswith("+"):
        return "added"
    return "context"
