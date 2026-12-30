import json
import os
import sys
import sqlite3
import subprocess
import tempfile
import time
import unittest
import urllib.request as http
from pathlib import Path
import grpc
from google.protobuf.struct_pb2 import Struct
from service import Worker


class TestDatabase(unittest.TestCase):
    def test_restart_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.sqlite'
            w = Worker(path)
            try:
                with self.assertRaises(ValueError):
                    w.call(op='upsert', items=[dict(id='a', vector=[1, 0]), dict(id='b', vector=[1])])
                self.assertEqual(w.call(op='export'), [])
                w.call(op='upsert', items=[dict(id='a', vector=[1, 0]), dict(id='b', vector=[0, 1])])
            finally:
                w.close()
            w = Worker(path)
            try:
                for mode in ('hnsw', 'ivf', 'pq', 'rerank', 'flat'):
                    self.assertEqual(w.call(op='search', mode=mode, vector=[1, 0])[0]['id'], 'a')
                w.call(op='upsert', items=[dict(id='a', vector=[-1, 0])])
                self.assertEqual(w.call(op='search', vector=[1, 0])[0]['id'], 'b')
                with self.assertRaises(ValueError):
                    w.call(op='search', vector=[0, 0])
            finally:
                w.close()

    def check_snapshot(self, mode, journal):
        axis = [1] + [0] * 7
        other = [0, 1] + [0] * 6

        def item(key, vec, group):
            return dict(id=key, vector=vec, metadata={'group': group, 'active': True})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'index.sqlite'
            with sqlite3.connect(path) as setup:
                self.assertEqual(setup.execute(f'PRAGMA journal_mode={journal}').fetchone()[0], journal)
            setup.close()
            w = Worker(path)
            try:
                def search(group='x', k=5, probes=64, method=mode):
                    hits = w.call(op='search', mode=method, vector=axis, k=k, probes=probes,
                                  filter={'group': group, 'active': True})
                    return [r['id'] for r in hits]

                w.call(op='upsert', items=[item('a', axis, 'y'), item('b', other, 'x'),
                                           item('c', [-1] + [0] * 7, 'x'), item('d', axis, 'x')])
                self.assertEqual(search(k=1), ['d'])
                self.assertEqual(search('y'), ['a'])
                self.assertEqual(search(), ['d', 'b', 'c'])
                self.assertEqual(search('absent'), [])
                self.assertEqual(search(probes=1), search(probes=1, method='ivf'))
                with self.assertRaises(ValueError):
                    w.call(op='upsert', items=[item('d', other, 'y'), item('bad', [1], 'x')])
                self.assertEqual(search(k=1), ['d'])
                w.call(op='delete', id='d')
                self.assertEqual(search(), ['b', 'c'])
                with sqlite3.connect(path) as external:
                    external.execute('UPDATE embeddings SET body=? WHERE id=?',
                                     (json.dumps(item('c', axis, 'x')), 'c'))
                    self.assertEqual(search(), ['b', 'c'])
                    external.commit()
                external.close()
                self.assertEqual(search(), ['c', 'b'])
                w.call(op='upsert', items=[item('c', other, 'y')])
                self.assertEqual(search(), ['b'])
                for key in ('a', 'b', 'c'):
                    w.call(op='delete', id=key)
                self.assertEqual(search(), [])
                wide = axis + [0] * 8
                w.call(op='upsert', items=[item('new', wide, 'x')])
                self.assertEqual(w.call(op='search', mode=mode, vector=wide)[0]['id'], 'new')
            finally:
                w.close()

    def test_sqlite_snapshots_and_filters(self):
        for journal in ('delete', 'wal'):
            with self.subTest(journal=journal):
                self.check_snapshot('ivf', journal)

    @unittest.skipUnless(os.getenv('AMPERE_TEST_GPU') == '1', 'requires a CUDA device')
    def test_gpu_snapshots_and_filters(self):
        for journal in ('delete', 'wal'):
            with self.subTest(journal=journal):
                self.check_snapshot('gpu', journal)

    def test_transports(self):
        api = subprocess.Popen([sys.executable, str(Path(__file__).with_name('service.py'))],
                               stdout=subprocess.PIPE, text=True, env=dict(os.environ, AMPERE_DB=':memory:', AMPERE_HTTP_PORT='0', AMPERE_GRPC_PORT='0'))
        try:
            rest, rpc = api.stdout.readline().split()
            with grpc.insecure_channel(f'127.0.0.1:{rpc}') as channel:
                grpc.channel_ready_future(channel).result(timeout=8)
                self.assertIsNone(api.poll())
                url = f'http://127.0.0.1:{rest}/vectors'
                body = dict(items=[dict(id='a', vector=[1, 0], metadata={'project': 'one'}),
                                   dict(id='b', vector=[0, 1], metadata={'project': 'two'})])
                with http.urlopen(url, json.dumps(body).encode(), timeout=5) as r:
                    self.assertEqual(json.load(r)['result'], 2)
                call = channel.unary_unary('/ampere.Database/Execute', request_serializer=Struct.SerializeToString,
                                           response_deserializer=Struct.FromString)
                request = Struct()
                request.update(dict(op='search', vector=[1, 0], filter={'project': 'two'}, k=1))
                self.assertEqual(call(request, timeout=5)['result'][0]['id'], 'b')
                with http.urlopen(http.Request(url+'/b', method='DELETE'), timeout=5) as r:
                    self.assertEqual(json.load(r)['result'], 1)
                self.assertEqual(len(call(request, timeout=5)['result']), 0)
        finally:
            api.terminate()
            api.wait()
            api.stdout.close()


if __name__ == '__main__':
    unittest.main()
