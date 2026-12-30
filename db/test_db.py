import json
import os
import sys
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
