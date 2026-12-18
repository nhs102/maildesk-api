"""Offline ablation: reorder the three saved hybrid candidates per supported question."""

import json

import httpx
import numpy as np
from tokenizers import Tokenizer

from app.models import session
from app.search import corpus, fingerprint
from evaluation.run import HERE
from scripts.download_models import WEIGHTS, download

MODEL = "ms-marco-MiniLM-L-6-v2"
REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
HASHES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_quantized.onnx": "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
}


def run():
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        for filename, checksum in HASHES.items():
            download(client, MODEL, REVISION, filename, checksum, WEIGHTS)
    root = WEIGHTS / MODEL
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=256)
    model = session(root / "model_quantized.onnx")
    articles = corpus()
    texts = {a.id: a.text for a in articles}
    experiment = {}
    for name in ["results.json", "challenge_results.json"]:
        report = json.loads((HERE / name).read_text())
        assert report["summary"]["corpus_sha256"] == fingerprint(articles)
        cases = [row for row in report["results"] if row["expected"]]
        updates = []
        for row in cases:
            ids = row["hybrid"]
            tokens = tok.encode_batch([(row["question"], texts[key]) for key in ids])
            inputs = {
                "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.array(
                    [t.attention_mask for t in tokens], dtype=np.int64
                ),
                "token_type_ids": np.array(
                    [t.type_ids for t in tokens], dtype=np.int64
                ),
            }
            scores = model.run(None, inputs)[0].reshape(-1)
            winner = ids[int(scores.argmax())]
            if winner != ids[0]:
                updates.append(
                    {
                        "question": row["question"],
                        "expected": row["expected"],
                        "before": ids[0],
                        "after": winner,
                    }
                )
        before = sum(r["expected"] == r["hybrid"][0] for r in cases)
        gains = sum(r["expected"] == r["after"] for r in updates)
        losses = sum(r["expected"] == r["before"] for r in updates)
        experiment[report["summary"]["split"]] = {
            "supported": len(cases),
            "hybrid_hits": before,
            "reranked_hits": before + gains - losses,
            "gains": gains,
            "losses": losses,
            "changes": updates,
        }
    return experiment


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
