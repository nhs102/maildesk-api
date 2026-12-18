"""Replay the synthetic set over HTTPS and compare with the recorded evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def check_response(body, articles):
    """Return the cited ID, or None for a valid abstention."""
    if body["status"] == "abstained":
        if body["sources"] or body["highlight"] or body["method"] != "abstained":
            raise ValueError("Abstention includes evidence or invalid method")
        return None
    if body["status"] != "answered" or len(body["sources"]) != 1:
        raise ValueError("Expected one source per answer")
    source = body["sources"][0]
    if source != articles[source["id"]] or body["answer"] != source["passage"]:
        raise ValueError("Source or answer differs from the indexed passage")
    highlight = body["highlight"]
    if highlight is not None and (not highlight or highlight not in body["answer"]):
        raise ValueError("Unverified highlight")
    method = "model_extract" if highlight else "evidence_fallback"
    if body["method"] != method:
        raise ValueError("Inconsistent answer method")
    return source["id"]


def verify(base_url):
    articles = {
        row["id"]: row
        for row in json.loads((HERE.parent / "data/articles.json").read_text())
    }
    cases = json.loads((HERE / "questions.json").read_text())
    baseline = {
        row["question"]: row["citation"]
        for row in json.loads((HERE / "results.json").read_text())["results"]
    }
    scores = Counter()
    changes = []
    with httpx.Client(base_url=base_url, timeout=65) as client:
        health = client.get("/health").raise_for_status().json()
        if health["status"] != "ok" or health["articles"] != len(articles):
            raise ValueError(f"Unexpected readiness response: {health}")
        for case in cases:
            question = case["question"]
            response = client.post("/answer", json={"question": question})
            body = response.raise_for_status().json()
            cited = check_response(body, articles)
            if cited != baseline[question]:
                changes.append(question)
            scores["answered"] += cited is not None
            scores["correct_citations"] += (
                cited is not None and cited == case["expected"]
            )
            scores["unsupported"] += case["expected"] is None
            scores["unsupported_abstentions"] += (
                cited is None and case["expected"] is None
            )
            scores["correct_decisions"] += cited == case["expected"]
    print(
        json.dumps(
            {
                "index": health["index"],
                "queries": len(cases),
                **scores,
                "changed_decisions": changes,
            },
            indent=2,
        )
    )
    if changes:
        raise SystemExit("Deployed source selections differ from the recorded run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Base URL of a Maildesk instance you control")
    verify(parser.parse_args().base_url)
