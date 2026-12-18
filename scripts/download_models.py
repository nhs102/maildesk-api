"""Fetch exact ONNX revisions once. No network access is required at inference time."""

import hashlib
import os
import time
from pathlib import Path

import httpx

WEIGHTS = Path(os.environ.get("MODEL_DIR", "weights"))
MODELS = {
    "all-MiniLM-L6-v2": (
        "751bff37182d3f1213fa05d7196b954e230abad9",
        {
            "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
            "onnx/model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
        },
    ),
    "flan-t5-small": (
        "311454e83bc784267fd7eef5940ee854144abbec",
        {
            "tokenizer.json": "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335",
            "onnx/encoder_model_quantized.onnx": "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90",
            "onnx/decoder_model_quantized.onnx": "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216",
        },
    ),
}


def download(client, name, revision, filename, digest, root):
    dest = root / name / Path(filename).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with dest.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                return
    url = f"https://huggingface.co/Xenova/{name}/resolve/{revision}/{filename}"
    temp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            sha = hashlib.sha256()
            with client.stream("GET", url) as stream, temp.open("wb") as handle:
                stream.raise_for_status()
                for chunk in stream.iter_bytes():
                    sha.update(chunk)
                    handle.write(chunk)
            if sha.hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {filename}")
            temp.replace(dest)
            return
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            temp.unlink(missing_ok=True)


def fetch_all(root=WEIGHTS):
    with httpx.Client(follow_redirects=True, timeout=90) as session:
        for model, (ref, files) in MODELS.items():
            for path, checksum in files.items():
                download(session, model, ref, path, checksum, root)
                print(f"Verified {model}/{path}", flush=True)


if __name__ == "__main__":
    fetch_all()
