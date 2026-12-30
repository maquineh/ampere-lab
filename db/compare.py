"""Single-query cosine search. See db/README.md for measurement boundaries."""
import argparse
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import faiss
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from service import Worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', default=os.getenv('AMPERE_BENCH_GPU') == '1', help='measure the CUDA-enabled worker')
    parser.add_argument('--baseline-worker', type=Path, help='also measure a v0.4 GPU binary')
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--queries', type=int, default=100)
    args = parser.parse_args()
    if args.rows < 64 or not 1 <= args.dim <= 2000 or args.queries < 1:
        parser.error('expected >=64 rows, dim 1..2000 and >=1 query')
    if args.baseline_worker and not args.gpu:
        parser.error('--baseline-worker requires --gpu')
    if args.gpu and args.dim % 8:
        parser.error('GPU dimensions must be divisible by 8')

    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(42)
    k, probes = 10, 8
    lists = min(64, int(np.sqrt(args.rows)))
    data = rng.standard_normal((args.rows + args.queries + 1, args.dim), dtype=np.float32)
    faiss.normalize_L2(data)
    x, warm, queries = data[:args.rows], data[args.rows], data[args.rows + 1:]
    truth = [np.argsort(-(x @ q), kind='stable')[:k] for q in queries]
    print(f'{platform.system()} {platform.machine()}, Python {platform.python_version()}, '
          f'NumPy {np.__version__}, faiss-cpu {version("faiss-cpu")} (1 thread)')
    print(f'seed=42 rows={len(x)} dim={args.dim} queries={len(queries)} '
          f'k={k} lists={lists} probes={probes}')

    def measure(name, search):
        start = time.perf_counter()
        search(warm)
        first = (time.perf_counter() - start) * 1000
        times, hits = [], 0
        for q, expected in zip(queries, truth):
            start = time.perf_counter()
            ids = search(q)
            times.append((time.perf_counter() - start) * 1000)
            hits += len(set(ids).intersection(expected))
        p50, p95 = np.percentile(times, [50, 95])
        print(f'{name:24} first={first:.3f} ms p50={p50:.3f} ms p95={p95:.3f} ms '
              f'recall@{k}={hits / (k * len(queries)):.3f}', flush=True)

    def worker_bench(label, binary, modes):
        w = Worker(':memory:', binary)
        try:
            # Seed up to 64² rows so the incremental Ampere index trains the same
            # number of IVF lists as the FAISS and pgvector indexes.
            batch = 4096
            for start in range(0, len(x), batch):
                items = [dict(id=str(i), vector=x[i].tolist())
                         for i in range(start, min(start + batch, len(x)))]
                w.call(op='upsert', items=items)
            # Same CPU index preparation for both versions. First GPU call includes upload.
            w.call(op='search', mode='flat', vector=warm.tolist(), k=k)
            for mode in modes:
                def search(q):
                    rows = w.call(op='search', mode=mode, vector=q.tolist(), k=k, probes=probes)
                    return [int(r['id']) for r in rows]
                measure(f'{label} {mode}', search)
        finally:
            w.close()

    modes = ['flat', 'ivf', 'pq', 'rerank', 'hnsw']
    if args.gpu:
        modes.append('gpu')
    worker_bench('Ampere 0.5', None, modes)
    if args.baseline_worker:
        worker_bench('Ampere 0.4', args.baseline_worker.resolve(), ['gpu'])

    for idx in (faiss.IndexFlatIP(args.dim),
                faiss.IndexIVFFlat(faiss.IndexFlatIP(args.dim), args.dim, lists, faiss.METRIC_INNER_PRODUCT)):
        if not idx.is_trained:
            idx.train(x)
            idx.nprobe = probes
        idx.add(x)
        measure('FAISS CPU ' + type(idx).__name__, lambda q: idx.search(q[None], k)[1][0])

    hnsw = faiss.IndexHNSWFlat(args.dim, 12, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 64
    hnsw.hnsw.efSearch = 64
    hnsw.add(x)
    measure('FAISS CPU HNSW', lambda q: hnsw.search(q[None], k)[1][0])

    if 'DATABASE_URL' not in os.environ:
        print('pgvector skipped (set DATABASE_URL)')
        return
    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        register_vector(conn)
        pg, ext = conn.execute("SELECT current_setting('server_version'), extversion "
                               "FROM pg_extension WHERE extname='vector'").fetchone()
        print(f'PostgreSQL {pg}, pgvector {ext}')
        conn.execute(f'CREATE TEMP TABLE bench(id int, v vector({args.dim}))')
        with conn.cursor().copy('COPY bench FROM STDIN') as copy:
            for i, v in enumerate(x):
                copy.write_row((i, v))
        conn.execute('ANALYZE bench')

        def sql(q):
            return [r[0] for r in conn.execute(
                'SELECT id FROM bench ORDER BY v <=> %s LIMIT %s', (q, k))]

        measure('pgvector exact', sql)
        conn.execute(f'CREATE INDEX bench_ivf ON bench USING ivfflat(v vector_cosine_ops) WITH (lists={lists})')
        conn.execute(f'SET LOCAL ivfflat.probes={probes}')
        conn.execute('SET LOCAL enable_seqscan=off')
        measure('pgvector IVF', sql)
        conn.execute('DROP INDEX pg_temp.bench_ivf')
        conn.execute('CREATE INDEX ON bench USING hnsw(v vector_cosine_ops) WITH (m=12, ef_construction=64)')
        conn.execute('SET LOCAL hnsw.ef_search=64')
        measure('pgvector HNSW', sql)


if __name__ == '__main__':
    main()
