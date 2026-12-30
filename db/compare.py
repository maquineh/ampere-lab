"""Single-query end-to-end measurements, excluding training and warm-up."""
import os
import time
import faiss
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from service import Worker

faiss.omp_set_num_threads(1)
rng = np.random.default_rng(42)
n, d, k = 4096, 64, 10
x = rng.standard_normal((n+100, d), dtype=np.float32)
faiss.normalize_L2(x)
x, queries = x[:n], x[n:]
truth = np.argsort(-(queries @ x.T), axis=1)[:, :k]


def measure(name, search):
    search(queries[0])
    times, hits = [], 0
    for q, expected in zip(queries, truth):
        t = time.perf_counter()
        ids = search(q)
        times.append((time.perf_counter()-t)*1000)
        hits += len(set(ids).intersection(expected))
    print(f'{name:16} p50={np.median(times):.3f} ms p95={np.percentile(times,95):.3f} ms recall={hits/1000:.3f}')


w = Worker(':memory:')
try:
    w.call(op='upsert', items=[dict(id=str(i), vector=v.tolist()) for i, v in enumerate(x)])
    for mode in ['flat', 'ivf', 'pq', 'rerank', 'hnsw'] + (['gpu'] if os.getenv('AMPERE_BENCH_GPU') == '1' else []):
        measure('Ampere '+mode, lambda q: [int(r['id']) for r in w.call(op='search', mode=mode, vector=q.tolist(), k=k, probes=8)])
finally:
    w.close()
for idx in (faiss.IndexFlatIP(d), faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 64, faiss.METRIC_INNER_PRODUCT)):
    if not idx.is_trained:
        idx.train(x)
        idx.nprobe = 8
    idx.add(x)
    measure(type(idx).__name__, lambda q: idx.search(q[None], k)[1][0])
hnsw = faiss.IndexHNSWFlat(d, 12, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 64
hnsw.hnsw.efSearch = 64
hnsw.add(x)
measure("FAISS HNSW", lambda q: hnsw.search(q[None], k)[1][0])
if 'DATABASE_URL' in os.environ:
    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        register_vector(conn)
        conn.execute('CREATE TEMP TABLE bench(id int, v vector(64))')
        with conn.cursor().copy('COPY bench FROM STDIN') as copy:
            for i, v in enumerate(x):
                copy.write_row((i, v))
        conn.execute('ANALYZE bench')
        def sql(q):
            return [r[0] for r in conn.execute('SELECT id FROM bench ORDER BY v <=> %s LIMIT 10', (q,))]
        measure('pgvector exact', sql)
        conn.execute('CREATE INDEX bench_ivf ON bench USING ivfflat(v vector_cosine_ops) WITH (lists=64)')
        conn.execute('SET LOCAL ivfflat.probes=8')
        conn.execute('SET LOCAL enable_seqscan=off')
        measure('pgvector IVF', sql)
        conn.execute('DROP INDEX pg_temp.bench_ivf')
        conn.execute('CREATE INDEX ON bench USING hnsw(v vector_cosine_ops) WITH (m=12, ef_construction=64)')
        conn.execute('SET LOCAL hnsw.ef_search=64')
        measure('pgvector HNSW', sql)
else:
    print('pgvector skipped (set DATABASE_URL)')
