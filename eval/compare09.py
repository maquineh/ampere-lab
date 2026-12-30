"""Small local CPU latency check including each adapter's overhead."""

from contextlib import closing
import json, subprocess, tempfile, os
from time import perf_counter
import numpy as np
import faiss
from qdrant_client import QdrantClient, models

rng = np.random.default_rng(908)
data = rng.normal(size=(1041, 384)).astype("float32")
data /= np.linalg.norm(data, axis=1, keepdims=True)
base, queries = data[:1000], data[1000:]
truth = np.argsort(-(queries @ base.T))[:, :10]


def measure(fn):
    fn(queries[0])
    ms = []
    recall = []
    for q, target in zip(queries[1:], truth[1:]):
        start = perf_counter()
        ids = fn(q)
        ms.append((perf_counter() - start) * 1000)
        recall.append(len(set(ids) & set(target)) / 10)
    return dict(
        p50_ms=round(float(np.median(ms)), 4),
        p95_ms=round(float(np.percentile(ms, 95)), 4),
        recall10=float(np.mean(recall)),
    )


with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
    [os.getenv("AMPERE_VECTOR", "target/release/vector"), tmp + "/test.db"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
) as proc:

    def run(**body):
        proc.stdin.write(json.dumps(body) + "\n")
        proc.stdin.flush()
        result = json.loads(proc.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["result"]

    try:
        for offset in range(0, len(base), 100):
            run(
                op="upsert",
                items=[
                    dict(id=str(i), vector=x.tolist())
                    for i, x in enumerate(base[offset : offset + 100], offset)
                ],
            )
        result = {
            "ampere_stdio_flat": measure(
                lambda q: [
                    int(r["id"])
                    for r in run(op="search", mode="flat", vector=q.tolist(), k=10)
                ]
            )
        }
    finally:
        proc.stdin.close()
index = faiss.IndexFlatIP(384)
index.add(base)
result["faiss_flat_ip"] = measure(lambda q: index.search(q[None, :], 10)[1][0])
with closing(QdrantClient(":memory:")) as db:
    db.create_collection(
        "test",
        vectors_config=models.VectorParams(size=384, distance=models.Distance.DOT),
    )
    db.upsert(
        "test", points=models.Batch(ids=list(range(len(base))), vectors=base.tolist())
    )
    result["qdrant_local"] = measure(
        lambda q: [
            p.id for p in db.query_points("test", query=q.tolist(), limit=10).points
        ]
    )
print(json.dumps(result, indent=2))
