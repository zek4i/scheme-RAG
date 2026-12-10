"""Load scheme JSON files and turn them into section-level chunks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import HEADINGS, SCHEMES_DIR, SECTIONS


@dataclass(frozen=True)
class Chunk:
    id: str  # "<scheme_id>:<lang>:<section>"
    scheme_id: str
    lang: str
    section: str
    title: str
    heading: str
    body: str
    aliases: tuple[str, ...]
    source_url: str

    @property
    def index_text(self) -> str:
        """Text for lexical indexing: title + cross-script aliases + heading + body."""
        return " ".join([self.title, " ".join(self.aliases), self.heading, self.body])

    @property
    def dense_text(self) -> str:
        """Text for embedding / reranking (no alias soup)."""
        return f"{self.title}. {self.heading}. {self.body}"


def load_chunks(schemes_dir: Path | None = None) -> list[Chunk]:
    """One chunk per (scheme, language, section). Chunking by section keeps each chunk a
    self-contained answer unit, which beats fixed-size splitting for this kind of document."""
    schemes_dir = Path(schemes_dir) if schemes_dir else SCHEMES_DIR
    files = sorted(schemes_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No scheme JSON files found in {schemes_dir}")

    chunks: list[Chunk] = []
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        scheme_id = raw["id"]
        aliases = tuple(raw.get("aliases", []))
        for lang, block in raw["languages"].items():
            if lang not in HEADINGS:
                raise ValueError(f"{path.name}: language '{lang}' has no entry in config.HEADINGS")
            for section in SECTIONS:
                body = (block.get(section) or "").strip()
                if not body:
                    raise ValueError(f"{path.name}: missing '{section}' for language '{lang}'")
                chunks.append(
                    Chunk(
                        id=f"{scheme_id}:{lang}:{section}",
                        scheme_id=scheme_id,
                        lang=lang,
                        section=section,
                        title=block["title"],
                        heading=HEADINGS[lang][section],
                        body=body,
                        aliases=aliases,
                        source_url=raw.get("source_url", ""),
                    )
                )

    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk ids - check for repeated scheme ids")
    return chunks
