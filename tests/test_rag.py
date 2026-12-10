"""Chunking and the offline embedder (no database needed)."""

import math

from analyst_agent.rag import HashEmbedder, chunk_markdown, doc_files, l2_normalise


def test_chunks_follow_headings_and_keep_the_path():
    text = "# Policy\nIntro.\n\n## Refunds\nFive days.\n\n### Damaged\nPhoto needed.\n"
    chunks = chunk_markdown(text, "p.md")
    assert [c.heading for c in chunks] == [
        "Policy", "Policy > Refunds", "Policy > Refunds > Damaged",
    ]
    assert [c.chunk_id for c in chunks] == ["p.md#0", "p.md#1", "p.md#2"]
    assert chunks[1].content == "Five days."


def test_long_sections_are_split_on_paragraphs():
    para = "word " * 100
    text = "# Big\n" + "\n\n".join([para] * 6)
    chunks = chunk_markdown(text, "big.md", max_chars=1200)
    assert len(chunks) > 1
    assert all(len(c.content) <= 1200 for c in chunks)
    assert all(c.heading == "Big" for c in chunks)


def test_empty_sections_make_no_chunks():
    assert chunk_markdown("# Title\n\n## Empty\n\n## Also empty\n", "e.md") == []


def test_hash_embedder_is_repeatable_and_unit_length():
    emb = HashEmbedder(64)
    a, b = emb.embed(["free shipping over 100 euros", "free shipping over 100 euros"])
    assert a == b and len(a) == 64
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)


def test_hash_embedder_scores_shared_words_higher():
    emb = HashEmbedder()
    q, near, far = emb.embed(["vip customer", "a vip customer spends 5000", "parcels ship by dhl"])

    def cos(x, y):
        return sum(i * j for i, j in zip(x, y, strict=True))

    assert cos(q, near) > cos(q, far)


def test_doc_files_reads_a_folder_in_order(tmp_path):
    (tmp_path / "b.md").write_text("# B\nb", encoding="utf-8")
    (tmp_path / "a.md").write_text("# A\na", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("x", encoding="utf-8")
    assert [p.name for p in doc_files(tmp_path)] == ["a.md", "b.md"]


def test_l2_normalise_keeps_zero_vectors():
    assert l2_normalise([0.0, 0.0]) == [0.0, 0.0]


def test_bm25_and_pgvector_ids_name_the_same_sections():
    """Citations mean the same thing whichever docs store answered."""
    from pathlib import Path

    from analyst_agent.tools import DocsIndex

    docs = Path(__file__).resolve().parents[1] / "data" / "docs"
    bm25 = DocsIndex.from_file(docs)
    by_id = dict(zip(bm25.ids, bm25.chunks, strict=True))
    chunks = [c for f in doc_files(docs) for c in chunk_markdown(f.read_text("utf-8"), f.name)]
    assert sorted(by_id) == sorted(c.chunk_id for c in chunks)
    for chunk in chunks:
        assert chunk.content.splitlines()[0] in by_id[chunk.chunk_id]
