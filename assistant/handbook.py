"""Structured Markdown parser and chunking utilities for the HR handbook."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+(.+)|Appendix\s+([A-Z]):\s+(.+))$")
_SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+)$")
_ABBR_RE = re.compile(r"^-\s*([A-Z&]+):\s*([^.(]+)")


@dataclass(frozen=True)
class Section:
    """One numbered policy section (e.g. '4.2 Earned leave') from the handbook."""

    section_id: str
    title: str
    chapter_id: str
    chapter_title: str
    chapter_intro: str
    body: str
    is_superseded: bool
    is_appendix: bool

    @property
    def full_title(self) -> str:
        return f"{self.section_id} {self.title}"

    @property
    def context_text(self) -> str:
        """Full section text including chapter context for display or LLM grounding."""
        parts = [f"Chapter {self.chapter_id}: {self.chapter_title}"]
        if self.chapter_intro and "|" in self.chapter_intro:
            parts.append(self.chapter_intro)
        parts.append(f"### {self.full_title}\n{self.body}")
        return "\n\n".join(parts)


@dataclass(frozen=True)
class HandbookIndexData:
    """Parsed representation of the handbook markdown."""

    sections: list[Section]
    active_sections: list[Section]
    abbreviations: dict[str, str]


def parse_handbook(markdown: str) -> HandbookIndexData:
    """Parse handbook Markdown into chapter-aware Section objects and abbreviations."""
    sections: list[Section] = []
    chapter_id = ""
    chapter_title = ""
    chapter_intro_lines: list[str] = []
    in_contents = False

    cur_sec_id: str | None = None
    cur_sec_title = ""
    cur_sec_lines: list[str] = []

    def flush_section() -> None:
        nonlocal cur_sec_id, cur_sec_title, cur_sec_lines
        if cur_sec_id is None:
            return
        body = "\n".join(cur_sec_lines).strip()
        intro = "\n".join(chapter_intro_lines).strip()
        is_appendix = not chapter_id.isdigit()
        is_superseded = (
            chapter_id == "A"
            or "superseded" in chapter_title.lower()
            or "no longer in force" in intro.lower()
            or "superseded by" in cur_sec_title.lower()
        )
        sections.append(
            Section(
                section_id=cur_sec_id,
                title=cur_sec_title,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                chapter_intro=intro,
                body=body,
                is_superseded=is_superseded,
                is_appendix=is_appendix,
            )
        )
        cur_sec_id = None
        cur_sec_title = ""
        cur_sec_lines = []

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## Contents"):
            in_contents = True
            continue

        chap_match = _CHAPTER_RE.match(line)
        if chap_match:
            in_contents = False
            flush_section()
            if chap_match.group(1):
                chapter_id = chap_match.group(1)
                chapter_title = chap_match.group(2).strip()
            else:
                chapter_id = chap_match.group(3)
                chapter_title = chap_match.group(4).strip()
            chapter_intro_lines = []
            continue

        if in_contents:
            continue

        sec_match = _SECTION_RE.match(line)
        if sec_match:
            flush_section()
            cur_sec_id = sec_match.group(1).strip()
            cur_sec_title = sec_match.group(2).strip()
            cur_sec_lines = []
            continue

        if cur_sec_id is not None:
            cur_sec_lines.append(line)
        elif chapter_id:
            chapter_intro_lines.append(line)

    flush_section()

    abbreviations = _extract_abbreviations(sections)
    active_sections = [s for s in sections if not s.is_superseded]
    return HandbookIndexData(
        sections=sections,
        active_sections=active_sections,
        abbreviations=abbreviations,
    )


def _extract_abbreviations(sections: list[Section]) -> dict[str, str]:
    """Read abbreviation definitions from Appendix B (or any Abbreviations section)."""
    abbrs: dict[str, str] = {}
    for sec in sections:
        if sec.section_id.startswith("B.") or "abbreviation" in sec.title.lower():
            for line in sec.body.splitlines():
                m = _ABBR_RE.match(line.strip())
                if m:
                    key = m.group(1).strip().lower()
                    val = m.group(2).strip().rstrip(".,;").lower()
                    abbrs[key] = val
    return abbrs


def fixed_word_chunks(
    markdown: str, chunk_words: int = 120, overlap: int = 30
) -> list[dict[str, str]]:
    """Alternative fixed-size word chunker used for RESEARCH.md chunking comparison."""
    words = markdown.split()
    step = max(1, chunk_words - overlap)
    chunks: list[dict[str, str]] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_words])
        sec_matches = re.findall(r"###\s+([A-Z]\.\d+|\d+\.\d+)\s+([^\n]+)", piece)
        sec_id = sec_matches[0][0] if sec_matches else None
        chunks.append({"section_id": sec_id or "", "text": piece})
        if start + chunk_words >= len(words):
            break
    return chunks
