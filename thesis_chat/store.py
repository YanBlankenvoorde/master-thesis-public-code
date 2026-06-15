from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
import json
import os
import shutil

from .content import (
    ContentLibrary,
    knowledge_document_from_markdown,
    skill_document_from_markdown,
)


CONTENT_DIRECTORIES = {
    "knowledge": "knowledge",
    "skills": "skills",
}
BASELINE_REVISION = "jads-v1"


@dataclass(frozen=True)
class ContentChange:
    source_label: str
    changed: bool


@dataclass(frozen=True)
class ContentProposal:
    proposal_id: str
    source_label: str
    before_markdown: str
    after_markdown: str
    before_sha256: str
    after_sha256: str


class ContentConflictError(RuntimeError):
    pass


class MaintainedContentStore:
    def __init__(
        self,
        baseline_knowledge_directory: Path,
        baseline_skills_directory: Path,
        state_directory: Path,
    ) -> None:
        self.baseline_knowledge_directory = baseline_knowledge_directory
        self.baseline_skills_directory = baseline_skills_directory
        self.state_directory = state_directory
        self.knowledge_directory = state_directory / "knowledge"
        self.skills_directory = state_directory / "skills"
        self.audit_path = state_directory / "content-audit.jsonl"
        self.revision_path = state_directory / "baseline-revision"
        self._lock = RLock()
        self.initialize()

    def initialize(self) -> None:
        with self._lock:
            self.knowledge_directory.mkdir(parents=True, exist_ok=True)
            self.skills_directory.mkdir(parents=True, exist_ok=True)
            baseline_migrated = self._requires_baseline_migration()
            if baseline_migrated:
                self._replace_directory(
                    self.baseline_knowledge_directory,
                    self.knowledge_directory,
                )
                self._replace_directory(
                    self.baseline_skills_directory,
                    self.skills_directory,
                )
            else:
                self._copy_missing(
                    self.baseline_knowledge_directory,
                    self.knowledge_directory,
                )
                self._copy_missing(
                    self.baseline_skills_directory,
                    self.skills_directory,
                )
            self._write_revision()
            self.library()
            if baseline_migrated:
                self._append_audit(
                    action="baseline_migration",
                    actor="system",
                    source_label=BASELINE_REVISION,
                )

    def library(self) -> ContentLibrary:
        return ContentLibrary(
            knowledge_directory=self.knowledge_directory,
            skills_directory=self.skills_directory,
        )

    def update(
        self,
        source_label: str,
        markdown: str,
        actor: str,
    ) -> ContentChange:
        proposal = self.propose(source_label, markdown)
        if proposal is None:
            return ContentChange(source_label=source_label, changed=False)
        return self.approve(proposal, actor)

    def propose(
        self,
        source_label: str,
        markdown: str,
    ) -> ContentProposal | None:
        with self._lock:
            target = self._target_path(source_label)
            self._validate(source_label, target, markdown)
            previous = target.read_text(encoding="utf-8")
            if previous == markdown:
                return None

            before_sha256 = _digest(previous)
            after_sha256 = _digest(markdown)
            return ContentProposal(
                proposal_id=_proposal_id(
                    source_label,
                    before_sha256,
                    after_sha256,
                ),
                source_label=source_label,
                before_markdown=previous,
                after_markdown=markdown,
                before_sha256=before_sha256,
                after_sha256=after_sha256,
            )

    def approve(
        self,
        proposal: ContentProposal,
        actor: str,
    ) -> ContentChange:
        _validate_proposal(proposal)
        with self._lock:
            target = self._target_path(proposal.source_label)
            current = target.read_text(encoding="utf-8")
            current_sha256 = _digest(current)
            if current_sha256 == proposal.after_sha256:
                if not self._has_audit_record(
                    action="update",
                    proposal_id=proposal.proposal_id,
                ):
                    self._append_audit(
                        action="update",
                        actor=actor,
                        source_label=proposal.source_label,
                        before=proposal.before_markdown,
                        after=proposal.after_markdown,
                        proposal_id=proposal.proposal_id,
                    )
                return ContentChange(
                    source_label=proposal.source_label,
                    changed=False,
                )
            if current_sha256 != proposal.before_sha256:
                raise ContentConflictError(
                    "The maintained file changed after this proposal "
                    "was created."
                )
            self._validate(
                proposal.source_label,
                target,
                proposal.after_markdown,
            )
            temporary = target.with_name(f".{target.name}.next")
            try:
                temporary.write_text(
                    proposal.after_markdown,
                    encoding="utf-8",
                )
                os.replace(temporary, target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            try:
                self.library()
            except Exception:
                temporary.write_text(current, encoding="utf-8")
                os.replace(temporary, target)
                raise
            try:
                self._append_audit(
                    action="update",
                    actor=actor,
                    source_label=proposal.source_label,
                    before=current,
                    after=proposal.after_markdown,
                    proposal_id=proposal.proposal_id,
                )
            except Exception:
                temporary.write_text(current, encoding="utf-8")
                os.replace(temporary, target)
                self.library()
                raise
            return ContentChange(
                source_label=proposal.source_label,
                changed=True,
            )

    def reject(
        self,
        proposal: ContentProposal,
        actor: str,
    ) -> None:
        _validate_proposal(proposal)
        with self._lock:
            self._append_audit(
                action="proposal_rejected",
                actor=actor,
                source_label=proposal.source_label,
                before=proposal.before_markdown,
                after=proposal.after_markdown,
                proposal_id=proposal.proposal_id,
            )

    def reset(self, actor: str) -> None:
        with self._lock:
            self._replace_directory(
                self.baseline_knowledge_directory,
                self.knowledge_directory,
            )
            self._replace_directory(
                self.baseline_skills_directory,
                self.skills_directory,
            )
            self._write_revision()
            self.library()
            self._append_audit(
                action="reset",
                actor=actor,
                source_label="all",
            )

    def _target_path(self, source_label: str) -> Path:
        category, separator, filename = source_label.partition("/")
        directory_name = CONTENT_DIRECTORIES.get(category)
        if not separator or directory_name is None:
            raise KeyError(source_label)
        if Path(filename).name != filename or Path(filename).suffix != ".md":
            raise KeyError(source_label)

        directory = (
            self.knowledge_directory
            if directory_name == "knowledge"
            else self.skills_directory
        )
        target = directory / filename
        if not target.is_file():
            raise KeyError(source_label)
        return target

    def _validate(
        self,
        source_label: str,
        target: Path,
        markdown: str,
    ) -> None:
        if source_label.startswith("knowledge/"):
            knowledge_document_from_markdown(target, markdown)
            return
        if source_label.startswith("skills/"):
            candidate = skill_document_from_markdown(target, markdown)
            other_defaults = sum(
                skill.is_default
                for skill in self.library().skills
                if skill.source_label != source_label
            )
            if other_defaults + int(candidate.is_default) != 1:
                raise ValueError(
                    "An update must preserve exactly one default skill."
                )
            return
        raise KeyError(source_label)

    def _copy_missing(self, source: Path, destination: Path) -> None:
        for baseline_path in source.glob("*.md"):
            target = destination / baseline_path.name
            if not target.exists():
                shutil.copy2(baseline_path, target)

    def _requires_baseline_migration(self) -> bool:
        if self.revision_path.is_file():
            current_revision = self.revision_path.read_text(
                encoding="utf-8"
            ).strip()
            return current_revision != BASELINE_REVISION

        return any(self.knowledge_directory.glob("*.md")) or any(
            self.skills_directory.glob("*.md")
        )

    def _write_revision(self) -> None:
        self.revision_path.write_text(
            f"{BASELINE_REVISION}\n",
            encoding="utf-8",
        )

    def _replace_directory(self, source: Path, destination: Path) -> None:
        baseline_names: set[str] = set()
        for baseline_path in source.glob("*.md"):
            baseline_names.add(baseline_path.name)
            target = destination / baseline_path.name
            temporary = destination / f".{baseline_path.name}.reset"
            try:
                shutil.copy2(baseline_path, temporary)
                os.replace(temporary, target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise

        for path in destination.glob("*.md"):
            if path.name not in baseline_names:
                path.unlink()

    def _append_audit(
        self,
        action: str,
        actor: str,
        source_label: str,
        before: str = "",
        after: str = "",
        proposal_id: str = "",
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "actor": actor,
            "source_label": source_label,
        }
        if proposal_id:
            record["proposal_id"] = proposal_id
        if action in {"update", "proposal_rejected"}:
            record["before_sha256"] = _digest(before)
            record["after_sha256"] = _digest(after)

        existing = (
            self.audit_path.read_text(encoding="utf-8")
            if self.audit_path.is_file()
            else ""
        )
        temporary = self.audit_path.with_name(
            f".{self.audit_path.name}.next"
        )
        try:
            temporary.write_text(
                f"{existing}{json.dumps(record, sort_keys=True)}\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.audit_path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def _has_audit_record(
        self,
        action: str,
        proposal_id: str,
    ) -> bool:
        if not self.audit_path.is_file():
            return False
        return any(
            record.get("action") == action
            and record.get("proposal_id") == proposal_id
            for record in (
                json.loads(line)
                for line in self.audit_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            )
        )


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _proposal_id(
    source_label: str,
    before_sha256: str,
    after_sha256: str,
) -> str:
    value = f"{source_label}:{before_sha256}:{after_sha256}"
    return sha256(value.encode("utf-8")).hexdigest()[:16]


def _validate_proposal(proposal: ContentProposal) -> None:
    if _digest(proposal.before_markdown) != proposal.before_sha256:
        raise ValueError("The proposal baseline does not match its digest.")
    if _digest(proposal.after_markdown) != proposal.after_sha256:
        raise ValueError("The proposed content does not match its digest.")
    expected_id = _proposal_id(
        proposal.source_label,
        proposal.before_sha256,
        proposal.after_sha256,
    )
    if proposal.proposal_id != expected_id:
        raise ValueError("The proposal identifier is invalid.")
