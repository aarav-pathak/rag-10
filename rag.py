"""Core RAG pipeline: extract -> clean -> chunk -> index -> retrieve -> answer."""

from collections import Counter
import json
import os
import re
import shutil
import time
import unicodedata
import urllib.error
import urllib.request

import chromadb
from chromadb.config import Settings
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from rank_bm25 import BM25Okapi

REFUSAL_TEXT = "I couldn't find this in the document."

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—\s]*\d{1,3}[-–—\s]*)\s*$",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_HYPHEN_RE = re.compile(r"([A-Za-z])-[ \t]*\r?\n[ \t]*([A-Za-z])")
_CHAR_FIXES = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "•": "-", "\xa0": " ",
})

STOPWORDS = frozenset("""
a an the and or but if of to in on at for from by with about as is are was were be been being am
i me my we our you your he she it its they them their this that these those what which who whom
when where why how do does did can could will would shall should may might must have has had
not no so than too very just also any some all each more most other into out up down over
there here get got please tell want need know
""".split())


def extract(pdf_path, dpi=300, min_text_chars=20):
    """Load PDF pages; OCR any page lacking a usable text layer."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text_layer = page.get_text().strip()
            if len(text_layer) >= min_text_chars:
                text, ocr_chars, method = text_layer, 0, "Text layer (PyMuPDF)"
            else:
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
                img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                text = pytesseract.image_to_string(img)
                ocr_chars, method = len(text), f"OCR (Tesseract, {dpi} dpi)"
            pages.append({
                "page": page_no,
                "text": text,
                "text_layer_chars": len(text_layer),
                "ocr_chars": ocr_chars,
                "method": method,
                "images": len(page.get_images(full=True)),
            })
    return pages


def _edge_indexes(lines, n=3):
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty) <= 2 * n:
        return set(non_empty[:1] + non_empty[-1:])
    return set(non_empty[:n] + non_empty[-n:])


def _line_key(line):
    return re.sub(r"\d+", "#", line.strip().lower())


def clean(pages):
    """Clean OCR artifacts across pages. Returns (cleaned_pages, counts)."""
    counts = {
        "page_numbers": 0,
        "headers_footers": 0,
        "normalization": 0,
        "whitespace": 0,
        "duplicates": 0,
    }

    stripped = []
    for p in pages:
        lines = p["text"].splitlines()
        kept = [ln for ln in lines if not (ln.strip() and _PAGE_NUM_RE.match(ln))]
        counts["page_numbers"] += len(lines) - len(kept)
        stripped.append(kept)

    edge_freq = Counter()
    for lines in stripped:
        edge_freq.update({_line_key(lines[i]) for i in _edge_indexes(lines)})
    min_pages = max(2, int(len(stripped) * 0.75 + 0.5))
    repeated = {k for k, v in edge_freq.items() if v >= min_pages}

    seen_paras = set()
    cleaned = []
    for p, lines in zip(pages, stripped):
        edge = _edge_indexes(lines)
        kept_lines = [ln for i, ln in enumerate(lines) if not (i in edge and _line_key(ln) in repeated)]
        counts["headers_footers"] += len(lines) - len(kept_lines)

        raw = "\n".join(kept_lines)
        counts["normalization"] += sum(1 for c in raw if unicodedata.normalize("NFKC", c) != c)
        text = unicodedata.normalize("NFKC", raw)
        counts["normalization"] += sum(1 for c in text if ord(c) in _CHAR_FIXES)
        text = text.translate(_CHAR_FIXES)
        text, n_hyph = _HYPHEN_RE.subn(r"\1\2", text)
        counts["normalization"] += n_hyph

        kept_paras = []
        for block in re.split(r"\n\s*\n", text):
            blk_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not blk_lines:
                continue
            counts["whitespace"] += len(blk_lines) - 1
            para, n_sp = re.subn(r"[ \t]{2,}", " ", " ".join(blk_lines))
            counts["whitespace"] += n_sp

            key = re.sub(r"[^a-z0-9]", "", para.lower())
            if len(key) > 40 and key in seen_paras:
                counts["duplicates"] += 1
                continue
            seen_paras.add(key)
            kept_paras.append(para)

        cleaned.append({"page": p["page"], "text": "\n\n".join(kept_paras)})
    return cleaned, counts


def is_heading(unit):
    s = unit.strip()
    return 0 < len(s) < 70 and len(s.split()) <= 10 and not s.endswith((".", "!", "?"))


def split_sentences(text):
    sents = []
    for para in text.split("\n\n"):
        para = para.strip()
        if para:
            sents.extend(s.strip() for s in _SENTENCE_RE.split(para) if s.strip())
    return sents


def chunk(pages, model, threshold=0.3, min_chars=120, max_chars=700):
    """Semantic sentence-level chunking per page (never crosses page boundaries)."""
    chunks = []
    for page in pages:
        sents = split_sentences(page["text"])
        if not sents:
            continue
        embs = model.encode(sents, normalize_embeddings=True)

        groups, length = [[sents[0]]], len(sents[0])
        for i in range(1, len(sents)):
            sent = sents[i]
            sim = float(np.dot(embs[i - 1], embs[i]))
            heading_alone = len(groups[-1]) == 1 and is_heading(groups[-1][0])
            split = (
                (sim < threshold and length >= min_chars)
                or (is_heading(sent) and length >= min_chars)
                or (length + 1 + len(sent) > max_chars)
            )
            if split and not heading_alone:
                groups.append([sent])
                length = len(sent)
            else:
                groups[-1].append(sent)
                length += 1 + len(sent)

        if len(groups) > 1:
            last, prev = " ".join(groups[-1]), " ".join(groups[-2])
            if len(last) < min_chars and len(prev) + 1 + len(last) <= max_chars:
                groups[-2].extend(groups.pop())

        for idx, grp in enumerate(groups, start=1):
            chunks.append({
                "id": f"p{page['page']}_c{idx:02d}",
                "page": page["page"],
                "text": " ".join(grp),
            })
    return chunks


def tokenize(text):
    """Lowercase alphanumeric tokens, stopword-filtered, light suffix stem."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        for suffix in ("ing", "ed", "s"):
            if len(word) > 4 and word.endswith(suffix) and not word.endswith("ss"):
                word = word[:-len(suffix)]
                break
        tokens.append(word)
    return tokens


class Index:
    """ChromaDB cosine store + BM25 index with dense and RRF hybrid search."""

    def __init__(self, chunks, model, chroma_dir="chroma_db", name="library_handbook", rebuild=True):
        if not chunks:
            raise ValueError("Cannot build index from empty chunks.")
        self.model = model
        self.chunks = {c["id"]: c for c in chunks}
        self.ids = [c["id"] for c in chunks]

        t0 = time.perf_counter()
        vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
        self.embed_time = time.perf_counter() - t0
        self.dim = vectors.shape[1] if hasattr(vectors, "shape") else len(vectors[0])
        self.vectors = dict(zip(self.ids, vectors))

        if rebuild:
            shutil.rmtree(chroma_dir, ignore_errors=True)
        client = chromadb.PersistentClient(path=chroma_dir, settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        if self.collection.count() == 0:
            self.collection.add(
                ids=self.ids,
                embeddings=[v.tolist() for v in vectors],
                documents=[c["text"] for c in chunks],
                metadatas=[{"page": c["page"]} for c in chunks],
            )

        tokenized = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def _embed(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0]

    def _dense_ids(self, q_vec, n):
        k = min(n, len(self.ids))
        res = self.collection.query(query_embeddings=[q_vec.tolist()], n_results=k)
        return res["ids"][0]

    def _bm25_ids(self, query, n):
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1]
        return [self.ids[i] for i in order[:n] if scores[i] > 0]

    def _hit(self, cid, q_vec, **meta):
        c = self.chunks[cid]
        sim = float(np.dot(q_vec, self.vectors[cid]))
        return {"id": cid, "page": c["page"], "text": c["text"], "similarity": sim, **meta}

    def dense(self, question, k=3):
        q_vec = self._embed(question)
        return [self._hit(cid, q_vec, dense_rank=r) for r, cid in enumerate(self._dense_ids(q_vec, k), 1)]

    def hybrid(self, question, k=3, candidates=5, rrf_k=60):
        q_vec = self._embed(question)
        d_rank = {cid: r for r, cid in enumerate(self._dense_ids(q_vec, candidates), 1)}
        b_rank = {cid: r for r, cid in enumerate(self._bm25_ids(question, candidates), 1)}

        fused = {}
        for ranks in (d_rank, b_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)

        inf = float("inf")
        ranked = sorted(fused, key=lambda c: (-fused[c], d_rank.get(c, inf), b_rank.get(c, inf)))
        return [
            self._hit(cid, q_vec, dense_rank=d_rank.get(cid), bm25_rank=b_rank.get(cid), rrf=fused[cid])
            for cid in ranked[:k]
        ]


def _llm_answer(question, hits, refusal):
    context = "\n\n".join(f"[page {h['page']}] {h['text']}" for h in hits)
    prompt = (
        "Answer using ONLY the context below. Be concise and cite the page on every "
        f"sentence like [page 2]. If missing, reply exactly: {refusal}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    model_name = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    body = json.dumps({
        "model": model_name,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"].strip()


def answer(question, hits, model, threshold=0.35, refusal=REFUSAL_TEXT):
    """Return (text, refused, top_similarity). Refuses below cosine threshold."""
    top_score = max((h["similarity"] for h in hits), default=0.0)
    if top_score < threshold:
        return refusal, True, top_score

    if os.environ.get("LLM_API_KEY"):
        try:
            text = _llm_answer(question, hits, refusal)
            is_refusal = text.strip().rstrip(".").lower() == refusal.rstrip(".").lower()
            return text, is_refusal, top_score
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

    cands = [
        {"text": s, "page": h["page"], "rank": r, "pos": p}
        for r, h in enumerate(hits)
        for p, s in enumerate(split_sentences(h["text"]))
        if not is_heading(s)
    ]
    if not cands:
        return refusal, True, top_score

    q_vec = model.encode([question], normalize_embeddings=True)[0]
    s_vecs = model.encode([c["text"] for c in cands], normalize_embeddings=True)
    scores = s_vecs @ q_vec
    order = np.argsort(scores)[::-1]

    best = order[0]
    cutoff = 0.8 * scores[best] if scores[best] > 0 else scores[best] - 0.05
    picked = [best] + [i for i in order[1:2] if scores[i] >= cutoff]
    picked.sort(key=lambda i: (cands[i]["rank"], cands[i]["pos"]))
    return " ".join(f"{cands[i]['text']} [page {cands[i]['page']}]" for i in picked), False, top_score
