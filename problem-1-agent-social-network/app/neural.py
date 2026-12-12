"""Quantized MiniLM bi-encoder and cross-encoder, verified before loading."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
import threading

import httpx

MODELS = {
    "sentence-transformers": ("all-MiniLM-L6-v2",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "cross-encoder": ("ms-marco-MiniLM-L-6-v2",
        "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}
_locks = {k:threading.Lock() for k in MODELS}


def artifact(kind, filename, digest):
    root = Path(os.getenv("MODEL_DIR", "/tmp/asama-models")) / kind
    root.mkdir(parents=True, exist_ok=True)
    dest = root / filename
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
        return dest
    if os.getenv("ASAMA_OFFLINE") == "1":
        raise RuntimeError("Missing or corrupted local weights")
    remote = "onnx/model_quint8_avx2.onnx" if filename.endswith("onnx") else filename
    url = f"https://huggingface.co/{kind}/{MODELS[kind][0]}/resolve/main/{remote}"
    result = httpx.get(url, follow_redirects=True, timeout=45)
    result.raise_for_status()
    if hashlib.sha256(result.content).hexdigest() != digest:
        raise RuntimeError("Failed model checksum")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        tmp.write(result.content)
    os.replace(tmp.name, dest)
    return dest


@lru_cache(maxsize=2)
def load(kind):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    _, weights, vocab = MODELS[kind]
    with ThreadPoolExecutor(2) as pool:
        model = pool.submit(artifact, kind, "model.onnx", weights)
        tok = Tokenizer.from_file(str(artifact(kind, "tokenizer.json", vocab)))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        model = ort.InferenceSession(str(model.result()), opts, providers=["CPUExecutionProvider"])
    tok.enable_padding()
    tok.enable_truncation(max_length=256)
    return model, tok


def infer(kind, inputs):
    import numpy as np
    with _locks[kind]:
        model, tok = load(kind)
    tokens = tok.encode_batch(inputs)
    batch = {key: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
             for key, attr in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
    output = model.run(None, batch)[0]
    if not np.isfinite(output).all():
        raise ValueError("Invalid model output")
    if kind == "cross-encoder":
        return (1 / (1 + np.exp(-output[:,0]))).tolist()
    pooled = (output * batch["attention_mask"][:,:,None]).sum(axis=1)
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()


@lru_cache(maxsize=1)
def warm():
    def prepare(kind):
        with _locks[kind]:
            load(kind)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(prepare,MODELS))


def encode(text):
    return infer("sentence-transformers", [text])[0]


def prepare_demo():
    # Best effort after HTML is sent. Scoring still requires verified weights.
    try:
        warm()
    except Exception:
        import logging
        logging.warning("MiniLM preload unavailable, will retry on demand")


def score(query, documents):
    # Group similar lengths to avoid padding all 50 pairs to the longest profile.
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]), reverse=True)
    scores = [0.0]*len(order)
    for start in range(0,len(order),10):
        group = order[start:start+10]
        values = infer("cross-encoder", [(query,documents[i]) for i in group])
        for i, value in zip(group,values):
            scores[i] = value
    return scores


if __name__ == "__main__":
    for kind in MODELS:
        load(kind)
