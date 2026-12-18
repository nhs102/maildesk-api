"""Evaluate the deployed pipeline components on labeled synthetic questions."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from app.main import init_desk
from app.search import (
    ENCODER_SHA256,
    LEXICAL_WEIGHT,
    MemoryIndex,
    corpus,
    fingerprint,
    read_index,
)
from app.service import MIN_COSINE, reason_to_abstain

HERE = Path(__file__).resolve().parent
SETS = {"dev": "questions.json", "challenge": "challenge.json"}


def questions_for(split):
    sets = {key: json.loads((HERE / path).read_text()) for key, path in SETS.items()}
    all_text = [
        " ".join(q["question"].lower().split()) for qs in sets.values() for q in qs
    ]
    assert len(all_text) == len(set(all_text)), "Duplicate benchmark question"
    return sets[split]


def evaluate(backend, split="dev"):
    questions = questions_for(split)
    articles = corpus()
    reference = {a.id: a for a in articles}
    if split == "challenge":
        assert {q["expected"] for q in questions} == {*reference, None}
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
            # Hold the scope rules and cutoff fixed when comparing source decisions.
            vector = desk.search.encoder.embed([question])[0]
            scores = desk.search.index.scores(vector)
            if backend == "postgres":
                np.testing.assert_allclose(scores, mirror.scores(vector), atol=1e-5)
            dense = replace(
                ranking, combined=ranking.dense, confidence=float(scores.max())
            )
            dense_id = (
                None if reason_to_abstain(question, dense) else dense.combined[0].id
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
                    "vector_decision": dense_id,
                    "method": response.method,
                    "reason": response.reason,
                    "correct_citation": hit if citation else None,
                    "text": response.answer,
                    "highlight": response.highlight,
                    "ms": round(ms, 2),
                }
            )
    known = [r for r in rows if r["expected"]]
    unknown = [r for r in rows if not r["expected"]]
    answered = [r for r in rows if r["citation"]]
    assert len(known) == (40 if split == "dev" else 30) and len(unknown) == 10
    counts = Counter(r["method"] for r in rows)
    report = {
        "split": split,
        "encoder_sha256": ENCODER_SHA256,
        "lexical_weight": LEXICAL_WEIGHT,
        "min_cosine": MIN_COSINE,
        "backend": backend,
        "questions": len(questions),
        "supported": len(known),
        "answered": len(answered),
        "correct_citations": sum(r["correct_citation"] for r in answered),
        "correct_abstentions": sum(not r["citation"] for r in unknown),
        "vector_with_same_rules": {
            "answered": sum(r["vector_decision"] is not None for r in rows),
            "correct_sources": sum(
                r["vector_decision"] == r["expected"] for r in known
            ),
            "correct_decisions": sum(
                r["vector_decision"] == r["expected"] for r in rows
            ),
            "correct_abstentions": sum(r["vector_decision"] is None for r in unknown),
        },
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
    p.add_argument("--split", choices=SETS, default="dev")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--compare",
        type=Path,
        help="Verify the saved retrieval metrics and source decisions",
    )
    args = p.parse_args()
    result = evaluate(args.backend, args.split)
    print(json.dumps(result["summary"], indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.compare:
        expected = json.loads(args.compare.read_text())
        for key in (
            "corpus_sha256",
            "encoder_sha256",
            "lexical_weight",
            "min_cosine",
            "split",
            "retrieval",
            "correct_decisions",
        ):
            if result["summary"][key] != expected["summary"][key]:
                raise SystemExit(
                    f"Changed {key} on {args.split}. Review the generated report."
                )
        for current, saved in zip(result["results"], expected["results"], strict=True):
            for field in (
                "question",
                "expected",
                "hybrid",
                "citation",
                "reason",
                "vector_decision",
            ):
                if current[field] != saved[field]:
                    raise SystemExit(f"Changed {field} for {current['question']}")
    if args.split == "dev" and result["summary"]["correct_decisions"] < 40:
        raise SystemExit("Less than 40 of 50 expected citation/abstention decisions")
