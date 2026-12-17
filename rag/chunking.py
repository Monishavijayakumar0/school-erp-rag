"""Split markdown documents into overlapping, section-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs split on markdown headings."""
    sections, heading, buf = [], "Introduction", []
    for line in text.splitlines():
        m = re.match(r"^#{1,3}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    step, out, i = size - overlap, [], 0
    while i < len(words):
        out.append(words[i : i + size])
        if i + size >= len(words):
            break
        i += step
    return out


def chunk_document(path: Path, size: int = 120, overlap: int = 25) -> list[Chunk]:
    chunks = []
    for s_idx, (heading, body) in enumerate(split_sections(path.read_text(encoding="utf-8"))):
        for w_idx, words in enumerate(window(body.split(), size, overlap)):
            chunks.append(
                Chunk(
                    id=f"{path.stem}-{s_idx}-{w_idx}",
                    text=f"{heading}: {' '.join(words)}",
                    source=path.name,
                    section=heading,
                )
            )
    return chunks


def chunk_folder(folder: Path, **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for p in sorted(folder.glob("*.md")):
        out.extend(chunk_document(p, **kwargs))
    return out
