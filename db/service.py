"""Local REST and gRPC transport for the Rust worker."""
import json
import os
import subprocess
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import unquote

import grpc
from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import MessageToDict


class Worker:
    def __init__(self, path, binary=None):
        if binary is None:
            name = 'vector.exe' if os.name == 'nt' else 'vector'
            binary = Path(__file__).resolve().parents[1] / 'target' / 'release' / name
        self.proc = subprocess.Popen([str(binary), str(path)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding='utf8')
        self.lock = threading.Lock()

    def call(self, **req):
        with self.lock:
            print(json.dumps(req, allow_nan=False), file=self.proc.stdin, flush=True)
            reply = json.loads(self.proc.stdout.readline())
        if 'error' in reply:
            raise ValueError(reply['error'])
        return reply['result']

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()


def serve(worker):
    def rpc(request, context):
        try:
            reply = Struct()
            reply.update(dict(result=worker.call(**MessageToDict(request))))
            return reply
        except (TypeError, ValueError) as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            routes = {'/vectors': 'upsert', '/search': 'search'}
            if self.path not in routes:
                return self.send(404, {})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16 * 1024**2:
                    return self.send(413, {})
                data = json.loads(self.rfile.read(length))
                self.send(200, dict(result=worker.call(op=routes[self.path], **data)))
            except (ValueError, TypeError) as e:
                self.send(400, dict(error=str(e)))

        def do_DELETE(self):
            if not self.path.startswith('/vectors/') or not self.path[9:]:
                return self.send(404, {})
            self.send(200, dict(result=worker.call(op='delete', id=unquote(self.path[9:]))))

    server = grpc.server(ThreadPoolExecutor(4))
    method = grpc.unary_unary_rpc_method_handler(rpc, request_deserializer=Struct.FromString,
                                                 response_serializer=Struct.SerializeToString)
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('ampere.Database', {'Execute': method}),))
    port = server.add_insecure_port('127.0.0.1:' + os.getenv('AMPERE_GRPC_PORT','50051'))
    with HTTPServer(('127.0.0.1', int(os.getenv('AMPERE_HTTP_PORT','8080'))), Handler) as http:
        server.start()
        print(http.server_port, port, flush=True)
        try:
            http.serve_forever()
        finally:
            server.stop(0).wait()


if __name__ == '__main__':
    worker = Worker(os.getenv('AMPERE_DB', 'ampere.sqlite'))
    try:
        serve(worker)
    finally:
        worker.close()
