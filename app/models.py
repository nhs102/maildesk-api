"""Small CPU models, loaded from disk. No user text leaves the process."""

import gzip
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from scripts.download_models import MODELS


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    source = str(path)
    if not path.is_file() and path.with_suffix(".onnx.gz").is_file():
        # Restore the exact bytes in memory on first load, including on read-only hosts.
        with gzip.open(path.with_suffix(".onnx.gz"), "rb") as packed:
            source = packed.read()
        digest = MODELS[path.parent.name][1]["onnx/" + path.name]
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("Packed model checksum mismatch")
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


class Encoder:
    def __init__(self, root: Path):
        folder = root / "all-MiniLM-L6-v2"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        # Full-precision retrieval avoids CPU-specific int8 ranking flips on close scores.
        self.model = session(folder / "model.onnx")

    def embed(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(texts)
        ids = np.array([t.ids for t in tokens], dtype=np.int64)
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        hidden = self.model.run(["last_hidden_state"], inputs)[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(
            axis=1, keepdims=True
        )
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(
            np.float32
        )


class Generator:
    """Greedy FLAN-T5 generation with a fixed token budget."""

    def __init__(self, root: Path):
        folder = root / "flan-t5-small"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=384)
        self.encoder = session(folder / "encoder_model_quantized.onnx")
        self.decoder = session(folder / "decoder_model_quantized.onnx")

    def generate(self, question: str, passage: str) -> str:
        prompt = f"{passage}\n\nQ: {question}\nA:"
        ids = np.array([self.tokenizer.encode(prompt).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(
            ["last_hidden_state"], {"input_ids": ids, "attention_mask": mask}
        )[0]
        decoder_inputs = {
            "encoder_attention_mask": mask,
            "encoder_hidden_states": hidden,
        }
        output = [0]  # T5 decoder start token
        for _ in range(64):
            decoder_inputs["input_ids"] = np.array([output], dtype=np.int64)
            logits = self.decoder.run(["logits"], decoder_inputs)[0]
            token = int(logits[0, -1].argmax())
            if token == 1:  # end of sequence
                break
            output.append(token)
        return self.tokenizer.decode(output[1:], skip_special_tokens=True).strip()
