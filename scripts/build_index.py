import os
from pathlib import Path

import numpy as np

from app.models import Encoder
from app.search import DATA, ENCODER_SHA256, corpus, fingerprint


def main():
    articles = corpus()
    encoder = Encoder(Path(os.environ.get("MODEL_DIR", "weights")))
    vectors = encoder.embed([a.text for a in articles])
    np.savez_compressed(
        DATA / "index.npz",
        fingerprint=fingerprint(articles),
        encoder_sha256=ENCODER_SHA256,
        vectors=vectors,
    )
    print("Built", vectors.shape, "index of public help passages")


if __name__ == "__main__":
    main()
