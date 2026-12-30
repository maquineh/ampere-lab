"""Integration test. Run from repo root after cargo build --release --bin vector."""
import concurrent.futures
import http.server
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from urllib.error import HTTPError
from pathlib import Path

import grpc
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from google.protobuf.struct_pb2 import Struct

key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
jwk.update(kid="local", alg="RS256")


class Keys(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/realms/test/protocol/openid-connect/certs"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"keys": [jwk]}).encode())


keys = http.server.HTTPServer(("127.0.0.1", 0), Keys)
issuer = f"http://127.0.0.1:{keys.server_port}/realms/test"
threading.Thread(target=keys.serve_forever, daemon=True).start()


def token(role="read", **kwargs):
    claims = dict(iss=issuer, sub="user", aud="ampere", exp=int(time.time())+90,
                  typ="Bearer", realm_access={"roles": ["ampere-"+role]})
    claims.update(kwargs)
    return "Bearer " + jwt.encode(claims, key, algorithm="RS256", headers={"kid": "local"})


def request(path, body=None, auth=None, expected=200):
    req = urllib.request.Request("http://127.0.0.1:8080/"+path,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", "Authorization": auth or ""})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            assert res.status == expected
            return res.read().decode()
    except HTTPError as e:
        assert e.code == expected, (e.code, expected, e.read())
        return ""


with tempfile.TemporaryDirectory() as tmp:
    binary = "target/release/vector" + (".exe" if os.name == "nt" else "")
    env = dict(os.environ, KEYCLOAK_ISSUER=issuer, KEYCLOAK_AUDIENCE="ampere",
               AMPERE_WORKERS="2", AMPERE_BIND="127.0.0.1", AMPERE_DB=str(Path(tmp)/"test.sqlite"))
    proc = subprocess.Popen([binary, "--serve"], env=env)
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                if request("health") == "ok":
                    break
            except OSError:
                time.sleep(.05)
        read = token()
        q = {"vector": [1, 2], "mode": "hnsw"}
        data = {"items": [{"id": "item", "vector": [1, 2]}]}
        for bad in [None, token(exp=1), token(aud="wrong"), token(iss="unknown"), token(typ="ID")]:
            request("search", q, bad, 401)
        request("vectors", data, read, 403)
        request("vectors", data, token("write"))
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            hits = list(pool.map(lambda _: json.loads(request("search", q, read)), range(16)))
            assert all(r["result"][0]["id"] == "item" for r in hits)
        request("metrics", None, read, 403)
        assert "ampere_denied_total" in request("metrics", None, token("metrics"))
        msg = dict(jsonrpc="2.0", id=1, method="initialize")
        assert "tools" in json.loads(request("mcp", msg, read))["result"]["capabilities"]
        msg.update(method="tools/call", params=dict(name="vector_search", arguments=dict(q, op="delete", id="item")))
        assert "item" in request("mcp", msg, read)
        with grpc.insecure_channel("127.0.0.1:50051") as channel:
            call = channel.unary_unary("/ampere.Database/Execute", request_serializer=Struct.SerializeToString,
                                        response_deserializer=Struct.FromString)
            body = Struct()
            body.update(dict(q, op="search"))
            try:
                call(body, timeout=3)
                raise AssertionError("anonymous access")
            except grpc.RpcError as exc:
                assert exc.code() == grpc.StatusCode.UNAUTHENTICATED
            assert call(body, metadata=(("authorization", read),), timeout=3)["result"][0]["id"] == "item"
        print("PASS: RS256/JWKS, role checks, concurrency, metrics, REST, MCP and gRPC")
    finally:
        proc.terminate()
        proc.wait()
        keys.shutdown()
