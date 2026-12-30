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


scoped = os.getenv("TEST_PROJECTS") == "1"
level = 30
project = {"x-ampere-tenant":"one","x-gitlab-project":"42"} if scoped else {}

revision = 'a'*40
tree = {'old.rs':'1'*40, 'stable.md':'2'*40, '.env':'3'*40}
reads = []
revoked = False
advance = False

class Keys(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/v4/projects/"):
            assert self.headers["PRIVATE-TOKEN"] == "mock"
            global revision
            if self.path.startswith("/api/v4/projects/44/repository/"):
                if "/branches/main" in self.path:
                    payload=json.dumps({"commit":{"id":revision}}).encode()
                elif "/tree?" in self.path:
                    assert "ref="+revision in self.path
                    payload=json.dumps([dict(type="blob", path=k, id=v, mode="100644") for k,v in tree.items()]).encode()
                else:
                    blob=self.path.split("/")[-2]
                    reads.append(blob)
                    payload={"1":"let obsolete = 1;", "2":"Oracle JDBC timeout", "4":"pub fn new_version() -> i32 { 2 }"}[blob[0]].encode()
                    if advance:
                        revision="d"*40
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            allowed = [42,44] if revoked else [42,44,45]
            if self.path not in [f"/api/v4/projects/{i}/members/all/91" for i in allowed] or not level:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(id=91, state="active", access_level=level)).encode())
            return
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
    claims.update(ampere_tenant="one", gitlab_user_id="91")
    claims.update(kwargs)
    return "Bearer " + jwt.encode(claims, key, algorithm="RS256", headers={"kid": "local"})


def request(path, body=None, auth=None, expected=200):
    req = urllib.request.Request("http://127.0.0.1:8080/"+path,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={**project, "Content-Type": "application/json", "Authorization": auth or ""})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            assert res.status == expected
            return res.read().decode()
    except HTTPError as e:
        assert e.code == expected, (e.code, expected, e.read())
        return ""


with tempfile.TemporaryDirectory() as tmp:
    binary = os.getenv("TEST_BINARY","target/release/vector") + (".exe" if os.name == "nt" else "")
    env = dict(os.environ, KEYCLOAK_ISSUER=issuer, KEYCLOAK_AUDIENCE="ampere",
               AMPERE_WORKERS="2", AMPERE_BIND="127.0.0.1", AMPERE_DB=str(Path(tmp)/"test.sqlite"))
    if scoped:
        env.update(AMPERE_PROJECTS='{"one":[42,43,44,45],"two":[42]}', AMPERE_ROOT=tmp, AMPERE_GIT_REFS='{"one:44":"main"}',
                   GITLAB_API=f"http://127.0.0.1:{keys.server_port}/api/v4", GITLAB_READ_TOKEN="mock")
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
            assert call(body, metadata=(("authorization", read), *project.items()), timeout=3)["result"][0]["id"] == "item"
        if scoped:
            project["x-ampere-tenant"]="two"
            request("search", q, read, 403)
            assert json.loads(request("search", q, token(ampere_tenant="two")))["result"] == []
            project["x-ampere-tenant"]="one"
            project["x-gitlab-project"]="43"
            request("search", q, read, 403)
            project["x-gitlab-project"]="42"
            level = 20
            request("vectors", data, token("write"), 403)
            level = 0
            request("search", q, read, 403)
            request("mcp", msg, read, 403)
            level = 30
            project["x-ampere-tenant"]="two"
            graph = dict(nodes=[dict(id="a",label="Oracle timeout"),dict(id="b",label="Redis")],
                         links=[dict(source="a",target="b",relation="calls")])
            request("graphify", graph, token("write",ampere_tenant="two"))
            other=token(ampere_tenant="two")
            rows=json.loads(request("search",dict(text="Oracle timeout",k=1),other))["result"]
            assert rows[0]["metadata"]["links"][0]["target"]=="b"
            assert len(json.loads(request("embed",dict(text="Oracle"),other))["result"])==384
            assert json.loads(request("stats",None,other))["result"]["documents"]==2
            print("PASS: project isolation, GitLab revocation, Graphify, hybrid search and embeddings")
            project.update({"x-ampere-tenant":"one","x-gitlab-project":"44"})
            indexer=token("index")
            request("gitlab/sync", {"sync":True}, indexer,403)
            level=40
            def sync():
                return json.loads(request("gitlab/sync", {"sync":True}, indexer))["result"]
            assert sync()["upserted"]==2 and len(reads)==2
            assert sync()["unchanged"] and len(reads)==2
            revision="b"*40
            del tree["old.rs"]
            tree["new.rs"]="4"*40
            change=sync()
            assert change["removed"]==1 and change["upserted"]==1 and len(reads)==3
            revision="c"*40
            advance=True
            tree["new.rs"]="1"*40
            request("gitlab/sync",{"sync":True},indexer,409)
            project["x-gitlab-project"]="45"
            request("vectors",{"items":[{"id":"redis","text":"redis worker"}]},token("write"))
            project["x-gitlab-project"]="44"
            ctx=json.loads(request("gitlab/context",None,read))["result"]
            assert ctx and all(row["revision"] and row["text"] for row in ctx)
            if os.getenv("TEST_INTELLIGENCE")=="1":
                from intelligence.app import app
                from starlette.testclient import TestClient
                with TestClient(app) as client:
                    result=client.post("/rank",headers={"Authorization":read,"X-Ampere-Tenant":"one"},
                        json={"text":"new_version","projects":[44,45]})
                    assert result.status_code==200,result.text
                    source=result.json()["sources"][0]
                    assert source["name"]=="new_version" and source["sha"]=="b"*40
                    print("PASS: authorized Rust + Tree-sitter + ONNX reranking")
            multi=dict(text="Oracle timeout",projects=[44,45,44],k=5)
            hits=json.loads(request("search",multi,read))["result"]
            assert len(hits)==3 and {x["project"] for x in hits}=={44,45}
            assert any(x["metadata"].get("sha")=="b"*40 for x in hits)
            assert not any("obsolete" in x["metadata"]["text"] for x in hits)
            project["x-gitlab-project"]="44"
            msg["params"]["arguments"]=multi
            assert "redis" in request("mcp",msg,read)
            with grpc.insecure_channel("127.0.0.1:50051") as channel:
                call=channel.unary_unary("/ampere.Database/Execute",request_serializer=Struct.SerializeToString,response_deserializer=Struct.FromString)
                body=Struct()
                body.update(dict(multi,op="search"))
                assert len(call(body,metadata=(("authorization",read),*project.items()),timeout=5)["result"])==3
                revoked=True
                try:
                    call(body,metadata=(("authorization",read),*project.items()),timeout=5)
                    raise AssertionError("revoked project")
                except grpc.RpcError as exc:
                    assert exc.code()==grpc.StatusCode.PERMISSION_DENIED
            project["x-gitlab-project"]="45"
            request("gitlab/context",None,read,403)
            request("search",multi,read,403)
            request("mcp",msg,read,403)
            request("search",multi,other,403)
            print("PASS: incremental sync, SHA race, deletion and federated access revocation")
        print("PASS: RS256/JWKS, role checks, concurrency, metrics, REST, MCP and gRPC")
    finally:
        proc.terminate()
        proc.wait()
        keys.shutdown()
