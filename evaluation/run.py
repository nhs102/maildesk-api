"""Evaluate the deployed pipeline components on labeled synthetic questions."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from app.main import init_desk
from app.search import MemoryIndex, corpus, fingerprint, read_index

HERE = Path(__file__).resolve().parent


def evaluate(backend):
    questions = json.loads((HERE / "questions.json").read_text())
    articles = corpus()
    reference = {a.id: a for a in articles}
    assert len(questions) == len(set(item["question"] for item in questions)) == 50
    assert all(q["expected"] is None or q["expected"] in reference for q in questions)
    rows = []
    mirror = MemoryIndex(read_index(articles))
    with ExitStack() as stack:
        desk = init_desk(stack, backend)
        desk.answer("Can I pause mail while traveling?")
        for case in questions:
            question = case["question"]
            start = perf_counter()
            ranking = desk.search.search(question)
            response = desk.answer(question, ranking)
            ms = 1000 * (perf_counter() - start)
            if backend == "postgres":
                vector = desk.search.encoder.embed([question])[0]
                np.testing.assert_allclose(
                    desk.search.index.scores(vector), mirror.scores(vector), atol=1e-5
                )
            citation = response.sources[0] if response.sources else None
            hit = (
                citation is not None
                and case["expected"] == citation.id
                and reference[citation.id].url == citation.url
            )
            rows.append(
                {
                    **case,
                    "bm25": [a.id for a in ranking.lexical],
                    "vector": [a.id for a in ranking.dense],
                    "hybrid": [a.id for a in ranking.combined],
                    "cosine": round(ranking.confidence, 4),
                    "citation": citation.id if citation else None,
                    "method": response.method,
                    "correct_citation": hit if citation else None,
                    "text": response.answer,
                    "highlight": response.highlight,
                    "ms": round(ms, 2),
                }
            )
    known = [r for r in rows if r["expected"]]
    unknown = [r for r in rows if not r["expected"]]
    answered = [r for r in rows if r["citation"]]
    assert len(known) == 40 and len(unknown) == 10
    counts = Counter(r["method"] for r in rows)
    report = {
        "backend": backend,
        "corpus_sha256": fingerprint(articles),
        "parity_queries": len(rows) if backend == "postgres" else None,
        "retrieval": {
            mode: {
                f"hit@{k}": sum(r["expected"] in r[mode][:k] for r in known)
                / len(known)
                for k in [1, 3]
            }
            for mode in ["bm25", "vector", "hybrid"]
        },
        "citation_precision": sum(r["correct_citation"] for r in answered)
        / len(answered)
        if answered
        else None,
        "supported_coverage": sum(bool(r["citation"]) for r in known) / len(known),
        "unsupported_abstention": sum(not r["citation"] for r in unknown)
        / len(unknown),
        "correct_decisions": sum((r["expected"] == r["citation"]) for r in rows),
        "modes": dict(counts),
        "p50_ms": round(median(r["ms"] for r in rows), 1),
        "p95_ms": round(float(np.percentile([r["ms"] for r in rows], 95)), 1),
    }
    return {"summary": report, "results": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["postgres", "memory"], default="postgres")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = evaluate(args.backend)
    print(json.dumps(result["summary"], indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    if result["summary"]["correct_decisions"] < 40:
        raise SystemExit("Less than 40 of 50 expected citation/abstention decisions")
