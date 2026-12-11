"""CLI for the scanned-PDF hybrid RAG pipeline."""

import argparse
from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import platform
import time

import pytesseract
from sentence_transformers import SentenceTransformer

from evaluate import evaluate, load_golden, save_csv, summarize
from rag import Index, REFUSAL_TEXT, answer, chunk, clean, extract

STUDENT = "Aarav Pathak"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "library_handbook"
TOP_K = 3
REFUSAL_THRESHOLD = 0.35

DEMO_RETRIEVAL_Q = "Can I print my assignment in colour at the library, and what will it cost me?"
DEMO_QUESTIONS = [
    ("in scope", "My library card is missing. What do I need to do to get a new one?"),
    ("in scope", "I returned a book after the due date. How much fine will I have to pay?"),
    ("out of scope", "What is the hostel mess fee for this semester?"),
]


class Logger:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")

    def __call__(self, text=""):
        print(text)
        self.file.write(text + "\n")
        self.file.flush()

    def table(self, headers, rows):
        if not rows:
            return
        widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
        self(" | ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
        for r in rows:
            self(" | ".join(str(v).ljust(w) for v, w in zip(r, widths)))

    def close(self):
        self.file.close()


def _fmt(val, digits=2):
    return "-" if val in ("", None) else f"{float(val):.{digits}f}"


def _show_answer(log, label, question, index, model):
    hits = index.hybrid(question, k=TOP_K)
    ans, refused, score = answer(question, hits, model, threshold=REFUSAL_THRESHOLD, refusal=REFUSAL_TEXT)
    log(f"{label}: {question}")
    log(f"A: {ans}")
    log(f"Sources: {', '.join(h['id'] for h in hits)}")
    log(f"Refused: {'YES' if refused else 'NO'} (top score {score:.2f}, threshold {REFUSAL_THRESHOLD})")


def main():
    p = argparse.ArgumentParser(description="Scanned-PDF Hybrid RAG")
    p.add_argument("--doc", default="data/library_handbook_scanned.pdf")
    p.add_argument("--golden", default="golden_test_set.csv")
    p.add_argument("--out", default="results.csv")
    p.add_argument("--ask", help="Ask a single question and exit")
    p.add_argument("--no-interactive", action="store_true", help="Skip interactive prompt")
    p.add_argument("--no-rebuild", action="store_true", help="Reuse existing chroma_db")
    args = p.parse_args()

    t_start = time.perf_counter()
    log = Logger("terminal_output.txt")
    try:
        # STEP 0
        log("\n[STEP 0: RUN INFO]")
        libs = ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
        llm = os.environ.get("LLM_MODEL", "gpt-4o-mini") if os.environ.get("LLM_API_KEY") else "none (extractive)"
        log(f"Student  : {STUDENT}")
        log(f"Document : {Path(args.doc).name}")
        log(f"Python   : {platform.python_version()}")
        log(f"Packages : {', '.join(f'{lib}=={version(lib)}' for lib in libs)}")
        log(f"OCR      : Tesseract {pytesseract.get_tesseract_version()}")
        log(f"LLM      : {llm}")
        log(f"Started  : {datetime.now():%Y-%m-%d %H:%M:%S}")

        # STEP 1
        log("\n[STEP 1: LOAD & EXTRACT]")
        pages = extract(args.doc)
        log(f"Pages loaded: {len(pages)}")
        log.table(
            ["Page", "Text layer", "Images", "OCR chars", "Method"],
            [[pg["page"], pg["text_layer_chars"], pg["images"], pg["ocr_chars"], pg["method"]] for pg in pages],
        )
        log(f"Total chars: {sum(len(pg['text']) for pg in pages)}")

        # STEP 2
        log("\n[STEP 2: CLEAN]")
        cleaned, counts = clean(pages)
        before = sum(len(pg["text"]) for pg in pages)
        after = sum(len(pg["text"]) for pg in cleaned)
        log(f"Chars: {before} -> {after}")
        log.table(["Method", "Count"], [[k.replace("_", " ").title(), v] for k, v in counts.items()])
        log(f"Sample before (p1): {pages[0]['text'][:250]!r}")
        log(f"Sample after  (p1): {cleaned[0]['text'][:250]!r}")

        # STEP 3
        log("\n[STEP 3: CHUNK (SEMANTIC)]")
        model = SentenceTransformer(EMBED_MODEL)
        chunks = chunk(cleaned, model)
        lengths = [len(c["text"]) for c in chunks]
        log(f"Method: semantic (model={EMBED_MODEL.split('/')[-1]}, threshold=0.3, min=120, max=700)")
        log(f"Chunks: {len(chunks)} | length min={min(lengths)} avg={sum(lengths) // len(lengths)} max={max(lengths)}")
        for c in chunks[:2]:
            log(f"  {c['id']} (page {c['page']}): {c['text']}")

        # STEP 4 & 5
        index = Index(chunks, model, name=COLLECTION_NAME, rebuild=not args.no_rebuild)
        log("\n[STEP 4: EMBED]")
        log(f"Model: {EMBED_MODEL} | dim={index.dim} | vectors={len(chunks)} | time={index.embed_time:.2f}s")

        log("\n[STEP 5: VECTOR STORE]")
        log(f"Store: ChromaDB | collection={COLLECTION_NAME} | count={index.collection.count()} | metric=cosine")

        if args.ask:
            log("\n[QUERY]")
            _show_answer(log, "Q", args.ask, index, model)
            return

        # STEP 6
        log("\n[STEP 6: RETRIEVE (HYBRID SEARCH)]")
        log(f"Query: {DEMO_RETRIEVAL_Q}")
        hits = index.hybrid(DEMO_RETRIEVAL_Q, k=TOP_K)
        log.table(
            ["Rank", "Chunk", "Page", "Dense", "BM25", "RRF"],
            [[i, h["id"], h["page"], h["dense_rank"] or "-", h["bm25_rank"] or "-", f"{h['rrf']:.4f}"]
             for i, h in enumerate(hits, 1)],
        )

        # STEP 7
        log("\n[STEP 7: ANSWERS]")
        for i, (kind, q) in enumerate(DEMO_QUESTIONS, 1):
            tag = f"Q{i}" + (" (out of scope)" if kind == "out of scope" else "")
            _show_answer(log, tag, q, index, model)
            log()

        # STEP 8
        if Path(args.golden).exists():
            log(f"[STEP 8: EVALUATION (K = {TOP_K})]")
            golden = load_golden(args.golden)
            ans_fn = lambda q, h: answer(q, h, model, threshold=REFUSAL_THRESHOLD, refusal=REFUSAL_TEXT)
            all_rows, summaries = [], {}
            for name, fn in [("Naive RAG", index.dense), ("Required (Hybrid)", index.hybrid)]:
                rows = evaluate(name, fn, ans_fn, golden, k=TOP_K)
                all_rows.extend(rows)
                summaries[name] = summarize(rows)
                log(f"\nPipeline: {name}")
                log.table(
                    ["ID", "Hit@3", "RR", "Correct", "Faithful", "Refused"],
                    [[r["id"], "-" if r["hit@3"] == "" else r["hit@3"], _fmt(r["rr"]),
                      _fmt(r["correctness"]), _fmt(r["faithfulness"]), r["refused"]] for r in rows],
                )

            log("\nSUMMARY")
            log.table(
                ["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal rate"],
                [[name, _fmt(s["hit@3"]), _fmt(s["mrr"]), _fmt(s["correctness"]), _fmt(s["faithfulness"]),
                  f"{s['refusal_rate']:.2f} ({s['refused_out']} of {s['total_out']})"]
                 for name, s in summaries.items()],
            )
            naive, hybrid = summaries["Naive RAG"], summaries["Required (Hybrid)"]
            log(f"Wrongly refused in-scope: Naive {naive['wrongly_refused']} | Required {hybrid['wrongly_refused']}")
            log(f"Avg time/question       : Naive {naive['avg_time']:.2f}s | Required {hybrid['avg_time']:.2f}s")
            save_csv(all_rows, args.out)
            log(f"Saved: {args.out}")

        log(f"\nRUN COMPLETE: {time.perf_counter() - t_start:.1f}s")

        if args.no_interactive:
            return

        print("\nAsk a question (empty or 'exit' to quit):")
        n = 1
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            _show_answer(log, f"U{n}", q, index, model)
            n += 1
    finally:
        log.close()


if __name__ == "__main__":
    main()
