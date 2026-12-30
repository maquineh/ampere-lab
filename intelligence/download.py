from pathlib import Path
import hashlib, urllib.request, tempfile

ROOT = Path(__file__).resolve().parents[1] / "models" / "rank"
if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for key, digest in {
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "onnx/model_quantized.onnx": "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
    }.items():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / Path(key).name
            urllib.request.urlretrieve(
                "https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec/"
                + key,
                path,
            )
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Model integrity failure")
            path.replace(ROOT / path.name)
