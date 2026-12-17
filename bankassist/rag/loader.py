"""Load approved knowledge documents and split them into retrievable chunks.

Each Markdown file has a metadata header (doc_id, audience, version, effective
date, owner). Chunks are split by ``##`` section, which matches how policy
documents are written, and each chunk is prefixed with its document title and
section name ("contextual chunking") so a short section still carries its context.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

VALID_AUDIENCES = {"public", "customer", "employee"}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str           # contextualised text ("Title - Section. content") used for retrieval
    content: str        # section body only, sent to the LLM with title/section as attributes
    audience: str
    version: str
    effective_date: str


def _parse_front_matter(raw: str, path: Path) -> tuple[dict[str, str], str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name}: missing metadata header")
    end = lines.index("---", 1)
    meta = {}
    for line in lines[1:end]:
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    for required in ("doc_id", "title", "audience", "version", "effective_date"):
        if required not in meta:
            raise ValueError(f"{path.name}: missing '{required}'")
    if meta["audience"] not in VALID_AUDIENCES:
        raise ValueError(f"{path.name}: invalid audience '{meta['audience']}'")
    return meta, "\n".join(lines[end + 1:])


def load_knowledge_base(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"), path)
        sections: list[tuple[str, list[str]]] = [("Overview", [])]
        for line in body.splitlines():
            if line.startswith("## "):
                sections.append((line[3:].strip(), []))
            else:
                sections[-1][1].append(line)
        for index, (section, lines) in enumerate(sections):
            content = " ".join(line.strip() for line in lines if line.strip())
            if not content:
                continue
            chunks.append(Chunk(
                chunk_id=f"{meta['doc_id']}#{index}",
                doc_id=meta["doc_id"],
                title=meta["title"],
                section=section,
                text=f"{meta['title']} - {section}. {content}",
                content=content,
                audience=meta["audience"],
                version=meta["version"],
                effective_date=meta["effective_date"],
            ))
    return chunks
