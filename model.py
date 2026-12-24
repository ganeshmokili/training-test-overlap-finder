"""Download MiniLM once and encode questions on the CPU."""

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"
DEFAULT_DIR = Path.home() / ".cache" / "overlap-finder" / REVISION
FILES = {"tokenizer.json": "tokenizer.json", "model.onnx": "onnx/model_quantized.onnx"}


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        dest = folder / name
        if dest.is_file():
            continue
        url = f"https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/{REVISION}/{remote}"
        tmp = NamedTemporaryFile(dir=folder, delete=False)
        path = Path(tmp.name)
        try:
            with tmp, urlopen(url, timeout=120) as stream:
                copyfileobj(stream, tmp)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)


def encode(texts, folder):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if not all((folder / name).is_file() for name in FILES):
        raise ValueError("Run python model.py first, or choose --mode lexical.")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding(pad_token="[PAD]", pad_id=0)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    vectors = []
    for start in range(0, len(texts), 32):
        batch = tokenizer.encode_batch(texts[start:start + 32])
        ids = np.asarray([x.ids for x in batch], dtype=np.int64)
        mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
        values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {x.name: values[x.name] for x in session.get_inputs()})[0]
        # Ignore padding when averaging, then normalise so a dot product gives cosine similarity.
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        vectors.extend(pooled / np.maximum(norms, 1e-12))
    return np.asarray(vectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    download(parser.parse_args().dir)
