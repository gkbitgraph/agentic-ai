"""Chunking and the Postgres + pgvector store for Week 2 RAG.

Two chunking strategies, so they can be compared on the golden set:
  heading: one chunk per ## / ### section, embedded with a "Document > Section" header
  fixed:   fixed-size word windows with overlap, no headings (the naive baseline)

The store keeps every chunk with its embedding and a keyword index (tsvector), so the same
table serves vector search now and hybrid search later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ChunkStrategy = Literal["heading", "fixed"]

EMBED_DIM = 1536
FIXED_CHUNK_WORDS = 120
FIXED_OVERLAP_WORDS = 20


@dataclass
class Chunk:
    id: str
    doc: str  # file stem, e.g. "pto_policy"
    doc_title: str  # the document's # title
    policy_id: str  # from the front matter, e.g. "POL-108"; "" if none
    category: str
    effective: str
    section: str  # e.g. "Equity > Initial Grant", or "words 1-120" for fixed chunks
    chunk_index: int
    strategy: str
    text: str  # what is stored and shown as the source
    embed_text: str  # what is embedded (text plus its context header, for heading chunks)


# --- Chunking -------------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


def split_front_matter(markdown: str) -> tuple[dict[str, str], str]:
    """Read a leading ---/--- block of `key: value` lines. Returns (metadata, body)."""
    lines = markdown.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, markdown
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            meta = {}
            for line in lines[1:end]:
                key, sep, value = line.partition(":")
                if sep:
                    meta[key.strip()] = value.strip()
            return meta, "\n".join(lines[end + 1:])
    return {}, markdown


def _meta_fields(meta: dict[str, str], title: str) -> dict[str, str]:
    return {"doc_title": meta.get("title") or title, "policy_id": meta.get("id", ""),
            "category": meta.get("category", ""), "effective": meta.get("effective", "")}


def _doc_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return fallback


def chunk_by_heading(doc: str, markdown: str) -> list[Chunk]:
    """One chunk per ## or ### section. A ### section keeps its parent ## in its name."""
    meta, markdown = split_front_matter(markdown)
    fields = _meta_fields(meta, _doc_title(markdown, doc))
    title = fields["doc_title"]
    sections: list[tuple[str, list[str]]] = []
    h2 = ""
    current: tuple[str, list[str]] | None = None
    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m:
            level, name = len(m.group(1)), m.group(2).strip()
            if level == 1:
                continue
            if level == 2:
                h2 = name
                current = (name, [])
            else:
                current = (f"{h2} > {name}" if h2 else name, [])
            sections.append(current)
        elif current is not None:
            current[1].append(line)

    chunks = []
    for name, lines in sections:
        body = "\n".join(lines).strip()
        if not body:  # e.g. "## Equity" directly followed by "### Initial Grant"
            continue
        i = len(chunks)
        chunks.append(Chunk(
            id=f"{doc}#{i}", doc=doc, **fields, section=name, chunk_index=i,
            strategy="heading", text=body, embed_text=f"{title} > {name}\n\n{body}",
        ))
    return chunks


def chunk_fixed(doc: str, markdown: str, size: int = FIXED_CHUNK_WORDS,
                overlap: int = FIXED_OVERLAP_WORDS) -> list[Chunk]:
    """Naive baseline: word windows that ignore the document's structure."""
    meta, markdown = split_front_matter(markdown)
    fields = _meta_fields(meta, _doc_title(markdown, doc))
    words = markdown.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        body = " ".join(words[start:end])
        i = len(chunks)
        chunks.append(Chunk(
            id=f"{doc}#{i}", doc=doc, **fields, section=f"words {start + 1}-{end}",
            chunk_index=i, strategy="fixed", text=body, embed_text=body,
        ))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def chunk_document(doc: str, markdown: str, strategy: ChunkStrategy) -> list[Chunk]:
    return chunk_by_heading(doc, markdown) if strategy == "heading" else chunk_fixed(doc, markdown)


def load_corpus(folder: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


# --- Store ----------------------------------------------------------------------------------

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;
CREATE TABLE IF NOT EXISTS rag.chunks (
    id          text PRIMARY KEY,
    doc         text NOT NULL,
    doc_title   text NOT NULL,
    policy_id   text NOT NULL DEFAULT '',
    category    text NOT NULL DEFAULT '',
    effective   text NOT NULL DEFAULT '',
    section     text NOT NULL,
    chunk_index int  NOT NULL,
    strategy    text NOT NULL,
    text        text NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('english',
                        policy_id || ' ' || doc_title || ' ' || section || ' ' || text)) STORED,
    ingested_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON rag.chunks USING gin (tsv);
"""
# No vector index: at a few hundred chunks an exact scan takes milliseconds and never misses.
# Add HNSW (CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)) if this grows past ~100k.

_COLUMNS = "id, doc, doc_title, policy_id, category, effective, section, chunk_index, strategy, text"


class VectorStore:
    def __init__(self, url: str):
        self.url = url
        self._schema_ready = False

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.url, connect_timeout=10)
        if not self._schema_ready:
            conn.execute(SCHEMA_SQL)
            conn.commit()
            self._schema_ready = True
        register_vector(conn)
        return conn

    def replace(self, chunks: list[Chunk], vectors: list[list[float]], reset: bool) -> None:
        """Write chunks in one transaction. reset=True empties the table first; otherwise only
        the documents being ingested are replaced."""
        with self._connect() as conn, conn.cursor() as cur:
            if reset:
                cur.execute("DELETE FROM rag.chunks")
            else:
                cur.execute("DELETE FROM rag.chunks WHERE doc = ANY(%s)",
                            (sorted({c.doc for c in chunks}),))
            cur.executemany(
                f"INSERT INTO rag.chunks ({_COLUMNS}, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(c.id, c.doc, c.doc_title, c.policy_id, c.category, c.effective, c.section, c.chunk_index, c.strategy, c.text,
                  np.array(v, dtype=np.float32)) for c, v in zip(chunks, vectors)],
            )

    def vector_search(self, query_vector: list[float], k: int) -> list[dict]:
        """Cosine similarity (1 = same direction), best first."""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS}, 1 - (embedding <=> %s) AS score "
                "FROM rag.chunks ORDER BY embedding <=> %s LIMIT %s",
                (np.array(query_vector, dtype=np.float32),) * 2 + (k,),
            ).fetchall()
        return [_row(r) for r in rows]

    def keyword_search(self, query: str, k: int) -> list[dict]:
        """Postgres full-text search: catches exact terms like "AES-256" that embeddings blur."""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS}, ts_rank_cd(tsv, q) AS score "
                "FROM rag.chunks, websearch_to_tsquery('english', %s) q "
                "WHERE tsv @@ q ORDER BY score DESC LIMIT %s",
                (query, k),
            ).fetchall()
        return [_row(r) for r in rows]

    def stats(self) -> dict:
        with self._connect() as conn:
            n, docs, strategies = conn.execute(
                "SELECT count(*), count(DISTINCT doc), coalesce(array_agg(DISTINCT strategy), '{}') "
                "FROM rag.chunks").fetchone()
        return {"chunks": n, "documents": docs, "strategies": list(strategies)}


def _row(r) -> dict:
    keys = ["id", "doc", "doc_title", "policy_id", "category", "effective", "section", "chunk_index", "strategy", "text", "score"]
    d = dict(zip(keys, r))
    d["score"] = round(float(d["score"]), 4)
    return d
