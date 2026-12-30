"""Fetch checksum-pinned multilingual MiniLM files for local inference."""
from pathlib import Path
import hashlib
import sys
import tempfile
import urllib.request

REV = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
BASE = f"https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/{REV}/"
FILES = {
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
    "onnx/model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "onnx/model.onnx": "185ae63f47e17a7e8d30d0e6a3cde6a6e4b79bc5b81666ecffc279a6856ca113",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def fetch(key):
    out = Path("models") / Path(key).name
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        verify(out, FILES[key])
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as folder:
            tmp = Path(folder) / out.name
            urllib.request.urlretrieve(BASE+key, tmp)
            verify(tmp, FILES[key])
            tmp.replace(out)
    print(out.resolve())


if __name__ == "__main__":
    if sys.argv[1:] not in (["cpu"], ["cuda"]):
        raise SystemExit("python tools/model.py cpu|cuda")
    fetch("tokenizer.json")
    fetch("onnx/model.onnx" if sys.argv[1] == "cuda" else "onnx/model_quantized.onnx")
