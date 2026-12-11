"""Evaluation on golden_test_set.csv: Hit@3, MRR, Correctness, Faithfulness, Refusal."""

import csv
import re
import time

from rag import STOPWORDS


def _norm(text):
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9:]", " ", text.lower())).strip() + " "


def _words(text):
    return _norm(text).split()


def load_golden(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_relevant(chunk, row):
    if str(chunk["page"]) != str(row["page"]):
        return False
    evidence = _words(row["evidence"])
    chunk_words = set(_words(chunk["text"]))
    return sum(w in chunk_words for w in evidence) / max(len(evidence), 1) >= 0.8


def hit_and_rr(hits, row, k=3):
    for rank, chunk in enumerate(hits[:k], start=1):
        if is_relevant(chunk, row):
            return 1, 1.0 / rank
    return 0, 0.0


def correctness(ans, row):
    facts = [f for f in row["key_facts"].split(";") if f.strip()]
    if not facts:
        return 0.0
    ans_n = _norm(ans)
    return sum(_norm(f) in ans_n for f in facts) / len(facts)


def faithfulness(ans, hits):
    body = re.sub(r"\[page \d+\]", " ", ans)
    content = [w for w in _words(body) if w not in STOPWORDS]
    if not content:
        return 0.0
    ctx = set(_words(" ".join(h["text"] for h in hits)))
    return sum(w in ctx for w in content) / len(content)


def evaluate(name, search_fn, answer_fn, golden, k=3):
    rows = []
    for row in golden:
        t0 = time.perf_counter()
        hits = search_fn(row["question"])
        ans, refused, top_score = answer_fn(row["question"], hits)
        elapsed = time.perf_counter() - t0

        rec = {
            "pipeline": name,
            "id": row["id"],
            "type": row["type"],
            "question": row["question"],
            "hit@3": "",
            "rr": "",
            "correctness": "",
            "faithfulness": "",
            "refused": "yes" if refused else "no",
            "top_score": round(top_score, 4),
            "retrieved_ids": " ".join(h["id"] for h in hits),
            "retrieved_pages": " ".join(str(h["page"]) for h in hits),
            "answer": ans,
            "reference_answer": row["reference_answer"],
            "time_s": round(elapsed, 4),
        }
        if row["type"] == "in_scope":
            hit, rr = hit_and_rr(hits, row, k)
            rec["hit@3"] = hit
            rec["rr"] = round(rr, 4)
            rec["correctness"] = 0.0 if refused else round(correctness(ans, row), 4)
            rec["faithfulness"] = "" if refused else round(faithfulness(ans, hits), 4)
        rows.append(rec)
    return rows


def summarize(rows):
    in_s = [r for r in rows if r["type"] == "in_scope"]
    out_s = [r for r in rows if r["type"] == "out_of_scope"]
    answered = [r for r in in_s if r["refused"] == "no"]
    mean = lambda vals: sum(vals) / len(vals) if vals else 0.0
    refused_out = sum(r["refused"] == "yes" for r in out_s)
    return {
        "hit@3": mean([r["hit@3"] for r in in_s]),
        "mrr": mean([r["rr"] for r in in_s]),
        "correctness": mean([r["correctness"] for r in in_s]),
        "faithfulness": mean([r["faithfulness"] for r in answered]),
        "refusal_rate": refused_out / len(out_s) if out_s else 0.0,
        "refused_out": refused_out,
        "total_out": len(out_s),
        "wrongly_refused": len(in_s) - len(answered),
        "avg_time": mean([r["time_s"] for r in rows]),
    }


def save_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
