"""Business-document retrieval on Postgres + pgvector.

Pipeline:

    markdown files --chunk--> sections (heading path + text, ~1200 chars)
                   --embed--> vectors (LiteLLM: Gemini or Mistral; HashEmbedder offline)
                   --store--> rag.documents / rag.chunks (vector + full-text columns)

    question --embed--> vector search (cosine, HNSW)  \
             --------> keyword search (tsvector)       > reciprocal rank fusion -> top k

Every hit carries a stable id (``source#chunk_index``) so an answer can cite it, and the
cosine similarity of its vector match, so the graph can tell a weak retrieval from a good one.

Writing (``ingest``) needs the admin connection. Searching (``PgVectorStore``) only needs a
role with SELECT on the ``rag`` schema.
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from analyst_agent.tools import tokenize

DEFAULT_EMBED_MODEL = "gemini/gemini-embedding-001"
DEFAULT_EMBED_DIM = 768
MAX_CHUNK_CHARS = 1200
RRF_K = 60  # the usual constant of reciprocal rank fusion
CANDIDATES = 20  # hits taken from each search before fusion
TEXT_SEARCH_CONFIG = "english"


# ------------------------------------------------------------------- chunking


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, e.g. "shipping_policy.md"
    index: int  # position in the file
    heading: str  # "Shipping policy > Free shipping"
    content: str

    @property
    def chunk_id(self) -> str:
        return f"{self.source}#{self.index}"


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_markdown(text: str, source: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """One chunk per section, split on headings; long sections are split on blank lines.

    The heading path ("Doc title > Section") goes with every chunk, so a chunk still makes
    sense on its own.
    """
    sections: list[tuple[str, list[str]]] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(path), [body]))
        lines.clear()

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2).strip()]
        else:
            lines.append(line)
    flush()

    chunks: list[Chunk] = []
    for heading, (body,) in sections:
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(source, len(chunks), heading, piece))
    return chunks


def _split_long(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    pieces, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = ""
        current = f"{current}\n\n{para}" if current else para
        while len(current) > max_chars:  # one paragraph longer than a chunk
            pieces.append(current[:max_chars])
            current = current[max_chars:]
    if current:
        pieces.append(current)
    return pieces


def doc_files(path: str | Path) -> list[Path]:
    """A markdown file, or every .md file under a folder (sorted, so ids are stable)."""
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob("*.md") if p.is_file())
    return [path]


# ------------------------------------------------------------------ embedders


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


class HashEmbedder:
    """Offline embedder: hashed word and word-pair features. No API key, fully repeatable.

    It is lexical, not semantic, so it is for tests, CI and a first local run. Real
    deployments use LiteLLMEmbedder.
    """

    # hashed words collide and share little: a related chunk scores far lower than with a
    # neural embedder, so the bar for a "weak" best match is lower too
    weak_below = 0.05

    def __init__(self, dim: int = DEFAULT_EMBED_DIM):
        self.dim = dim
        self.model = f"hash-{dim}"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        words = tokenize(text)
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        return l2_normalise(vector)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class LiteLLMEmbedder:
    """Embeddings through LiteLLM, so the provider is one setting (EMBED_MODEL).

    ``gemini/gemini-embedding-001`` takes a ``dimensions`` value (768 by default here);
    ``mistral/mistral-embed`` is always 1024, so set EMBED_DIM=1024 with it.
    """

    weak_below = 0.5  # cosine of a best match that probably does not answer the question

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, dim: int = DEFAULT_EMBED_DIM,
                 batch_size: int = 64, timeout_s: float = 30.0):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.timeout_s = timeout_s

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            kwargs: dict = {"model": self.model, "input": batch, "timeout": self.timeout_s}
            if not self.model.startswith("mistral/"):
                kwargs["dimensions"] = self.dim
            response = litellm.embedding(**kwargs)
            for item in sorted(response.data, key=lambda d: d["index"]):
                vector = list(item["embedding"])
                if len(vector) != self.dim:
                    raise ValueError(
                        f"{self.model} returned {len(vector)} dimensions, EMBED_DIM is {self.dim}."
                    )
                vectors.append(l2_normalise(vector))  # cut-down Gemini vectors are not unit
        return vectors


def embedder_from_env() -> Embedder:
    """EMBED_MODEL=hash uses the offline embedder; anything else goes through LiteLLM."""
    model = os.getenv("EMBED_MODEL") or DEFAULT_EMBED_MODEL
    dim = int(os.getenv("EMBED_DIM") or DEFAULT_EMBED_DIM)
    if model.startswith("hash"):
        return HashEmbedder(dim)
    return LiteLLMEmbedder(model, dim)


def to_pgvector(vector: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in vector) + "]"


# ------------------------------------------------------------------ the store


def schema_sql(dim: int) -> list[str]:
    """DDL of the RAG tables (idempotent). Run with the admin connection."""
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE SCHEMA IF NOT EXISTS rag",
        """CREATE TABLE IF NOT EXISTS rag.documents (
            id          bigserial PRIMARY KEY,
            source      text NOT NULL UNIQUE,
            title       text NOT NULL,
            sha256      text NOT NULL,
            embed_model text NOT NULL,
            ingested_at timestamptz NOT NULL DEFAULT now()
        )""",
        f"""CREATE TABLE IF NOT EXISTS rag.chunks (
            id          bigserial PRIMARY KEY,
            document_id bigint NOT NULL REFERENCES rag.documents(id) ON DELETE CASCADE,
            chunk_index int NOT NULL,
            chunk_id    text NOT NULL UNIQUE,
            heading     text NOT NULL,
            content     text NOT NULL,
            tsv         tsvector GENERATED ALWAYS AS (
                            to_tsvector('{TEXT_SEARCH_CONFIG}', heading || ' ' || content)
                        ) STORED,
            embedding   vector({dim}) NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON rag.chunks "
        "USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON rag.chunks USING gin (tsv)",
    ]


def stored_dim(conn) -> int | None:
    """Dimension of rag.chunks.embedding, or None if the table does not exist yet."""
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = to_regclass('rag.chunks') "
        "AND attname = 'embedding'"
    ).fetchone()
    return int(row[0]) if row else None


def ensure_schema(conn, dim: int) -> None:
    existing = stored_dim(conn)
    if existing is not None and existing != dim:
        raise ValueError(
            f"rag.chunks stores {existing}-dimension vectors but the embedder makes {dim}. "
            "Re-create the rag schema (pg_setup docs --rebuild) or change EMBED_DIM."
        )
    for statement in schema_sql(dim):
        conn.execute(statement)


def ingest(conn, paths: list[str | Path], embedder: Embedder, *, rebuild: bool = False) -> dict:
    """Chunk, embed and store every markdown file. Unchanged files are skipped.

    `conn` is a psycopg connection with write rights (the admin URL). A file whose content or
    embedding model changed is replaced; files no longer given are left alone.
    """
    if rebuild:
        conn.execute("DROP SCHEMA IF EXISTS rag CASCADE")
    ensure_schema(conn, embedder.dim)
    stats = {"files": 0, "skipped": 0, "chunks": 0}
    for path in [f for p in paths for f in doc_files(p)]:
        text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()
        source = path.name
        row = conn.execute(
            "SELECT id, sha256, embed_model FROM rag.documents WHERE source = %s", (source,)
        ).fetchone()
        if row and row[1] == digest and row[2] == embedder.model:
            stats["skipped"] += 1
            continue
        chunks = chunk_markdown(text, source)
        vectors = embedder.embed([f"{c.heading}\n{c.content}" for c in chunks]) if chunks else []
        title = chunks[0].heading.split(" > ")[0] if chunks else source
        with conn.transaction():
            if row:
                conn.execute("DELETE FROM rag.documents WHERE id = %s", (row[0],))
            doc_id = conn.execute(
                "INSERT INTO rag.documents (source, title, sha256, embed_model) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (source, title, digest, embedder.model),
            ).fetchone()[0]
            for chunk, vector in zip(chunks, vectors, strict=True):
                conn.execute(
                    "INSERT INTO rag.chunks (document_id, chunk_index, chunk_id, heading, "
                    "content, embedding) VALUES (%s, %s, %s, %s, %s, %s::vector)",
                    (doc_id, chunk.index, chunk.chunk_id, chunk.heading, chunk.content,
                     to_pgvector(vector)),
                )
        stats["files"] += 1
        stats["chunks"] += len(chunks)
    return stats


HYBRID_SQL = f"""
WITH vec AS (
    SELECT c.id, 1 - (c.embedding <=> %(q)s::vector) AS similarity,
           row_number() OVER (ORDER BY c.embedding <=> %(q)s::vector) AS rank
    FROM rag.chunks c
    ORDER BY c.embedding <=> %(q)s::vector
    LIMIT %(n)s
),
kw AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.query) DESC) AS rank
    FROM rag.chunks c
    -- any of the words, not all of them: the ranking sorts out the best matches
    CROSS JOIN (SELECT NULLIF(replace(plainto_tsquery('{TEXT_SEARCH_CONFIG}', %(text)s)::text,
                                      ' & ', ' | '), '')::tsquery AS query) AS q
    WHERE c.tsv @@ q.query
    ORDER BY ts_rank_cd(c.tsv, q.query) DESC
    LIMIT %(n)s
)
SELECT c.chunk_id, d.source, c.heading, c.content,
       COALESCE(1.0 / (%(k)s + vec.rank), 0) + COALESCE(1.0 / (%(k)s + kw.rank), 0) AS score,
       COALESCE(vec.similarity, 1 - (c.embedding <=> %(q)s::vector)) AS similarity,
       vec.rank AS vector_rank, kw.rank AS keyword_rank
FROM rag.chunks c
JOIN rag.documents d ON d.id = c.document_id
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN kw ON kw.id = c.id
WHERE vec.id IS NOT NULL OR kw.id IS NOT NULL
ORDER BY score DESC, c.chunk_id
LIMIT %(top_k)s
"""


class PgVectorStore:
    """Hybrid (vector + keyword) search over rag.chunks. Read-only: a SELECT role is enough."""

    kind = "pgvector"

    def __init__(self, url: str, embedder: Embedder, *, timeout_s: float = 5.0,
                 pool_size: int = 4, min_similarity: float | None = None):
        from psycopg_pool import ConnectionPool

        self.embedder = embedder
        env_bar = os.getenv("RAG_MIN_SIMILARITY")
        if min_similarity is None:
            min_similarity = float(env_bar) if env_bar else getattr(embedder, "weak_below", 0.3)
        self.min_similarity = min_similarity
        self.timeout_s = timeout_s
        self.pool = ConnectionPool(
            conninfo=url, min_size=1, max_size=pool_size, open=False,
            kwargs={"application_name": "analyst-rag"},
        )
        self.pool.open(wait=True, timeout=10)
        atexit.register(self.close)  # pool threads must stop before the interpreter does
        self._check_model()

    def close(self) -> None:
        self.pool.close()

    def __repr__(self) -> str:
        return f"PgVectorStore(model={self.embedder.model!r})"

    def _check_model(self) -> None:
        with self.pool.connection() as conn:
            models = [r[0] for r in conn.execute(
                "SELECT DISTINCT embed_model FROM rag.documents").fetchall()]
        if not models:
            raise ValueError("The rag store is empty. Run: python -m analyst_agent.pg_setup docs")
        if models != [self.embedder.model]:
            raise ValueError(
                f"The rag store was embedded with {models}, the query embedder is "
                f"{self.embedder.model!r}. Re-ingest or set EMBED_MODEL to match."
            )

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Best chunks first: {id, source, heading, text, score, similarity}."""
        if not query.strip():
            return []
        vector = to_pgvector(self.embedder.embed([query])[0])
        params = {"q": vector, "text": query, "n": CANDIDATES, "k": RRF_K, "top_k": top_k}
        with self.pool.connection() as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {int(self.timeout_s * 1000)}")
            conn.execute("SET LOCAL search_path = rag, public")  # public holds the vector type
            rows = conn.execute(HYBRID_SQL, params).fetchall()
            conn.rollback()
        return [
            {
                "id": chunk_id,
                "source": source,
                "heading": heading,
                "text": f"{heading}\n{content}" if heading else content,
                "score": round(float(score), 5),
                "similarity": round(float(similarity), 4),
            }
            for chunk_id, source, heading, content, score, similarity, _vr, _kr in rows
        ]
