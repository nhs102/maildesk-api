"""Fetch exact ONNX revisions once. No network access is required at inference time."""

import argparse
import gzip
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
            "onnx/model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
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


def download(client, name, revision, filename, digest, root, *, compress=False):
    dest = root / name / Path(filename).name
    compressed = compress and dest.suffix == ".onnx"
    if compressed:
        dest = dest.with_suffix(".onnx.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with gzip.open(dest, "rb") if compressed else dest.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                return
    url = f"https://huggingface.co/Xenova/{name}/resolve/{revision}/{filename}"
    temp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            sha = hashlib.sha256()
            with (
                client.stream("GET", url) as stream,
                (
                    gzip.open(temp, "wb", compresslevel=4)
                    if compressed
                    else temp.open("wb")
                ) as handle,
            ):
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


def fetch_all(root=WEIGHTS, *, compress=False):
    with httpx.Client(follow_redirects=True, timeout=90) as session:
        for model, (ref, files) in MODELS.items():
            for path, checksum in files.items():
                download(session, model, ref, path, checksum, root, compress=compress)
                print(f"Verified {model}/{path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Bundle ONNX files as gzip for serverless builds",
    )
    fetch_all(compress=parser.parse_args().compress)
