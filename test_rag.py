"""Minimal self-checks for rag.py, evaluate.py, and main.py."""

import math
import sys
import types


def _install_stubs():
    """Stub heavy optional deps only when not installed, so logic tests run anywhere."""
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            np = types.ModuleType("numpy")

            class _Arr(list):
                def tolist(self):
                    return list(self)

                def __matmul__(self, other):
                    return _Arr(sum(a * b for a, b in zip(row, other)) for row in self)

            np.dot = lambda a, b: sum(x * y for x, y in zip(a, b))
            np.argsort = lambda seq: sorted(range(len(seq)), key=lambda i: seq[i])
            np.array = lambda x: _Arr(x)
            sys.modules["numpy"] = np

    for name in ("pymupdf", "pytesseract", "PIL", "PIL.Image"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.ModuleType(name)

    if "chromadb" not in sys.modules:
        try:
            import chromadb  # noqa: F401
        except ImportError:
            chroma = types.ModuleType("chromadb")
            cfg = types.ModuleType("chromadb.config")
            cfg.Settings = lambda **kw: kw

            class _Col:
                def __init__(self):
                    self._ids, self._embs = [], []

                def count(self):
                    return len(self._ids)

                def add(self, ids, embeddings, documents, metadatas):
                    self._ids.extend(ids)
                    self._embs.extend(embeddings)

                def query(self, query_embeddings, n_results):
                    assert n_results <= len(self._ids), "n_results exceeded collection count"
                    q = query_embeddings[0]
                    scored = sorted(
                        zip(self._ids, self._embs),
                        key=lambda x: -sum(a * b for a, b in zip(q, x[1])),
                    )
                    return {"ids": [[cid for cid, _ in scored[:n_results]]]}

            class _Client:
                def __init__(self, **kw):
                    self.cols = {}

                def get_or_create_collection(self, name, **kw):
                    return self.cols.setdefault(name, _Col())

            chroma.PersistentClient = _Client
            sys.modules["chromadb"] = chroma
            sys.modules["chromadb.config"] = cfg

    if "rank_bm25" not in sys.modules:
        try:
            import rank_bm25  # noqa: F401
        except ImportError:
            rb = types.ModuleType("rank_bm25")

            class _BM25:
                def __init__(self, corpus):
                    self.corpus = corpus

                def get_scores(self, query):
                    q = set(query)
                    return [float(sum(w in q for w in doc)) for doc in self.corpus]

            rb.BM25Okapi = _BM25
            sys.modules["rank_bm25"] = rb


_install_stubs()

import numpy as np  # noqa: E402
import evaluate  # noqa: E402
import rag  # noqa: E402


class _FakeModel:
    """Deterministic unit-vector embedder using simple bag-of-keywords."""

    KEYS = ["library", "fine", "print", "colour", "card", "wifi", "book", "hostel"]

    def encode(self, texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            tl = t.lower()
            v = [1.0 if k in tl else 0.0 for k in self.KEYS]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append(np.array([x / norm for x in v]))
        return np.array(vecs)


def test_clean():
    pages = [
        {"page": 1, "text": "Header 2026\nBody line automa-\ntically wrapped.\n\nNote: Library cards are not transferable and never shareable.\nPage 1 of 2\nFooter"},
        {"page": 2, "text": "Header 2026\nSecond page “quoted” – text.\n\nNote: Library cards are not transferable and never shareable.\n- 2 -\nFooter"},
    ]
    cleaned, counts = rag.clean(pages)
    assert counts["page_numbers"] == 2
    assert counts["headers_footers"] == 4
    assert counts["duplicates"] == 1
    assert "automatically" in cleaned[0]["text"]
    assert '"quoted" - text.' in cleaned[1]["text"]


def test_chunk_index_answer():
    pages = [
        {"page": 1, "text": "Section 1: Fines\n\nLate fine is Rs 5 per book per day. Colour printing costs Rs 10 per page."},
    ]
    model = _FakeModel()
    chunks = rag.chunk(pages, model, min_chars=20, max_chars=200)
    assert chunks and chunks[0]["id"] == "p1_c01"

    idx = rag.Index(chunks, model, chroma_dir="/tmp/test_chroma_unused", rebuild=True)
    # Must not fail even when candidates=5 > len(chunks)
    hits = idx.hybrid("colour print cost", k=3, candidates=5)
    assert hits and hits[0]["page"] == 1

    ans, refused, _ = rag.answer("colour print cost", hits, model, threshold=0.2)
    assert not refused and "[page 1]" in ans

    hits_oos = idx.hybrid("hostel mess fee", k=3, candidates=5)
    ans_oos, refused_oos, _ = rag.answer("hostel mess fee", hits_oos, model, threshold=0.35)
    assert refused_oos and ans_oos == rag.REFUSAL_TEXT


def test_evaluate():
    row = {
        "id": "Q1",
        "type": "in_scope",
        "question": "Colour print cost?",
        "reference_answer": "Rs 10 per page.",
        "key_facts": "Rs 10 per page",
        "evidence": "Colour printing costs Rs 10 per page",
        "page": "1",
    }
    hits = [{"id": "p1_c01", "page": 1, "text": "Colour printing costs Rs 10 per page.", "similarity": 0.9}]
    rows = evaluate.evaluate(
        "Hybrid",
        lambda q: hits,
        lambda q, h: ("Colour printing costs Rs 10 per page. [page 1]", False, 0.9),
        [row],
    )
    s = evaluate.summarize(rows)
    assert s["hit@3"] == 1.0 and s["mrr"] == 1.0 and s["correctness"] == 1.0 and s["faithfulness"] == 1.0


if __name__ == "__main__":
    test_clean()
    test_chunk_index_answer()
    test_evaluate()
    print("All self-checks passed.")
