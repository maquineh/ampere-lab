import json, os, unittest, tempfile
from unittest.mock import patch
import httpx
from starlette.testclient import TestClient
from . import app
from .graph import symbols, rerank


def row(i):
    return dict(
        path="auth.rs" if i == 1 else "controller.py",
        line=1,
        end=2,
        revision="a" * 40,
        text="pub fn login() {}" if i == 1 else "def access():\n    login()",
    )


class Checks(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                AMPERE_GRAPH_DIR=self.enterContext(tempfile.TemporaryDirectory()),
            )
        )
        self.calls = []
        self.revoked = False

        def handle(req):
            self.calls.append(req.url.path)
            i = int(req.headers.get("x-gitlab-project", "1"))
            if self.revoked and i == 2:
                return httpx.Response(403)
            if (
                req.url.path == "/stats"
                and self.calls.count("/stats") == 4
                and self.deny
            ):
                self.revoked = True
                return httpx.Response(403)
            if req.url.path == "/metrics":
                return httpx.Response(200, text="ampere_requests_total 9\n")
            if req.url.path == "/search":
                return httpx.Response(
                    200,
                    json={
                        "result": [dict(id="git:auth.rs:1", metadata=row(1), project=1)]
                    },
                )
            return httpx.Response(200, json={"result": [row(i)]})

        self.deny = False
        self.client = TestClient(app.app)
        self.payload = {"text": "login", "projects": [1, 2]}
        self.enterContext(
            patch.object(
                app,
                "core",
                httpx.Client(
                    transport=httpx.MockTransport(handle), base_url="http://mock"
                ),
            )
        )

    def test_impact(self):
        result = self.client.post("/impact", json=self.payload).json()
        self.assertEqual(
            [(n["name"], n["depth"]) for n in result["sources"]],
            [("login", 0), ("access", 1)],
        )

    def test_languages(self):
        for ext, body in [
            ("java", "class X { void login() {} }"),
            ("ts", "function login(): void {}"),
            ("js", "function login() {}"),
        ]:
            self.assertIn(
                "login",
                [
                    n["name"]
                    for n in symbols(3, [dict(row(1), path="x." + ext, text=body)])
                ],
            )

    def test_denied(self):
        self.deny = True
        res = self.client.post("/impact", json=self.payload)
        self.assertEqual(res.status_code, 403)
        self.assertNotIn("login", res.text)

    def test_rank(self):
        res = self.client.post("/rank", json=self.payload).json()
        self.assertEqual(len(res["sources"]), 2)
        self.assertGreaterEqual(res["sources"][0]["logit"], res["sources"][1]["logit"])

    def test_chat(self):
        with patch("intelligence.app.httpx.Client") as factory:
            chat = factory.return_value.__enter__.return_value
            chat.post.return_value = httpx.Response(
                200, json={"message": {"content": "[0]"}}
            )
            self.assertEqual(
                self.client.post("/ask", json=self.payload).json()["answer"], "[0]"
            )
            self.assertIn(
                "auth.rs", chat.post.call_args.kwargs["json"]["messages"][1]["content"]
            )

    def test_gpu(self):
        with patch("subprocess.check_output", return_value="100,10240,9"):
            self.assertEqual(self.client.get("/monitor").json()["gpu"], [100, 10240, 9])

    def test_hook(self):
        with tempfile.TemporaryDirectory() as folder:
            path = app.Path(folder) / "token"
            path.write_text("test")
            with patch.dict(
                os.environ,
                AMPERE_HOOKS=json.dumps(
                    {
                        "1": dict(
                            secret="abc",
                            tenant="one",
                            branch="main",
                            token_file=str(path),
                        )
                    }
                ),
            ):
                data = {"project_id": 1, "ref": "refs/heads/main", "after": "a" * 40}
                self.assertEqual(self.client.post("/push", json=data).status_code, 403)
                headers = {"X-Gitlab-Event": "Push Hook", "X-Gitlab-Token": "abc"}
                self.assertTrue(
                    self.client.post("/push", headers=headers, json=data).json()[
                        "synced"
                    ]
                )
                data["ref"] = "refs/heads/dev"
                self.assertTrue(
                    self.client.post("/push", headers=headers, json=data).json()[
                        "ignored"
                    ]
                )
                self.assertEqual(self.calls, ["/gitlab/sync"])
