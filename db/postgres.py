"""Explicit, additive synchronization with a dedicated pgvector table."""
import os
import sys
import json
import psycopg
from pgvector.psycopg import register_vector
from service import Worker


def sync(worker, conn, direction):
    register_vector(conn)
    conn.execute("CREATE TABLE IF NOT EXISTS ampere_vectors(id text PRIMARY KEY, embedding vector NOT NULL, metadata jsonb NOT NULL)")
    if direction == 'push':
        rows = worker.call(op='export')
        with conn.cursor() as cur:
            cur.executemany("""INSERT INTO ampere_vectors VALUES (%s,%s::vector,%s::jsonb)
                ON CONFLICT(id) DO UPDATE SET embedding=excluded.embedding,metadata=excluded.metadata""",
                [(r['id'], json.dumps(r['vector']), json.dumps(r.get('metadata', {}))) for r in rows])
        return len(rows)
    if direction == 'pull':
        rows = conn.execute('SELECT id,embedding,metadata FROM ampere_vectors')
        return worker.call(op='upsert', items=[dict(id=i, vector=v.to_list() if hasattr(v,"to_list") else v.tolist(), metadata=m) for i, v, m in rows])
    raise ValueError('expected push or pull')


if __name__ == '__main__':
    w = Worker(os.getenv('AMPERE_DB', 'ampere.sqlite'))
    try:
        with psycopg.connect(os.environ['DATABASE_URL']) as conn:
            print(sync(w, conn, sys.argv[1]))
    finally:
        w.close()
