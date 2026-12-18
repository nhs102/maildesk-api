"""Same index and ranking math for embedded and serverless deployments."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from typing import Protocol

import numpy as np

from scripts.download_models import MODELS

DATA = Path(__file__).resolve().parents[1] / "data"
LEXICAL_WEIGHT = 0.05
ENCODER_SHA256 = MODELS["all-MiniLM-L6-v2"][1]["onnx/model.onnx"]
STOP_WORDS = frozenset(
    """
a an are as at be by can could did do does for from has have how i if in is it may me
my of on or that the this to was what when where which who will with would you
""".split()
)


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    passage: str
    url: str

    @property
    def text(self):
        return f"{self.title}. {self.passage}"


def corpus():
    rows = [Article(**row) for row in json.loads((DATA / "articles.json").read_text())]
    if len({row.id for row in rows}) != len(rows) or not rows:
        raise ValueError("Article IDs must be unique and nonempty")
    return rows


def fingerprint(articles):
    return hashlib.sha256(
        json.dumps([(a.id, a.text) for a in articles]).encode()
    ).hexdigest()


def tokens(text):
    # Keep common plural variants together (bank/banks, parcel/parcels).
    terms = re.findall(r"[a-z0-9]+", text.lower())
    return [
        t.removesuffix("s")
        if len(t) > 4 and not t.endswith(("ss", "us", "is", "ous"))
        else t
        for t in terms
        if t not in STOP_WORDS
    ]


class BM25:
    def __init__(self, articles):
        self.counts = [Counter(tokens(a.text)) for a in articles]
        self.lengths = [sum(doc.values()) for doc in self.counts]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(word for doc in self.counts for word in doc)
        self.idf = {
            word: log1p((len(articles) - n + 0.5) / (n + 0.5)) for word, n in df.items()
        }

    def score(self, question):
        terms = sorted(set(tokens(question)))
        scores = []
        for counts, length in zip(self.counts, self.lengths, strict=True):
            norm = 1.5 * (0.25 + 0.75 * length / self.avg)
            scores.append(
                sum(
                    self.idf.get(w, 0) * counts[w] * 2.5 / (counts[w] + norm)
                    for w in terms
                )
            )
        return np.array(scores)


class VectorSearch(Protocol):
    def scores(self, query: np.ndarray) -> np.ndarray: ...


class MemoryIndex:
    def __init__(self, vectors):
        self.matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def scores(self, query):
        return self.matrix @ (query / np.linalg.norm(query))


def read_index(articles):
    with np.load(DATA / "index.npz", allow_pickle=False) as index:
        if (
            str(index["fingerprint"]) != fingerprint(articles)
            or str(index.get("encoder_sha256", "")) != ENCODER_SHA256
        ):
            raise RuntimeError("Stale index. Run python -m scripts.build_index")
        vectors = index["vectors"]
    if vectors.shape != (len(articles), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid index")
    return vectors


@dataclass(frozen=True)
class Candidate:
    id: str
    title: str
    cosine: float
    lexical_bonus: float
    score: float


@dataclass
class Ranking:
    lexical: list[Article]
    dense: list[Article]
    combined: list[Article]
    confidence: float
    candidates: tuple[Candidate, ...] = ()


class Retriever:
    def __init__(self, articles, encoder, index: VectorSearch):
        self.articles = articles
        self.encoder = encoder
        self.index = index
        self.bm25 = BM25(articles)

    def search(self, question):
        lexical = self.bm25.score(question)
        sims = self.index.scores(self.encoder.embed([question])[0])
        # BM25 can break close semantic ties. It cannot bypass the cosine cutoff.
        bonus = LEXICAL_WEIGHT * lexical / max(lexical.max(), 1.0)
        hybrid = sims + bonus

        def top(scores):
            return [
                self.articles[i]
                for i in np.argsort(-scores, kind="stable")[:3]
                if scores[i] > 0
            ]

        order = np.argsort(-hybrid, kind="stable")[:3]
        candidates = tuple(
            Candidate(
                self.articles[i].id,
                self.articles[i].title,
                float(sims[i]),
                float(bonus[i]),
                float(hybrid[i]),
            )
            for i in order
        )
        return Ranking(
            top(lexical), top(sims), top(hybrid), candidates[0].cosine, candidates
        )
