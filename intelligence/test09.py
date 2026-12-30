import unittest, tempfile, os, httpx
from unittest.mock import patch
from .store import refresh, resolve
from tools.review import diff, sonar


class Test09(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                AMPERE_GRAPH_DIR=self.enterContext(tempfile.TemporaryDirectory()),
            )
        )

    def test_graph(self):
        def load(i, code, blob, tenant="a"):
            return list(
                refresh(
                    tenant,
                    i,
                    [dict(path="foo.py", line=1, revision="r", blob=blob, text=code)],
                )
            )

        server = load(1, '@app.get("/users/{id}")\ndef user(): pass', "a")
        client = load(
            2, 'def action():\n    requests.get("https://service/users/123")', "b"
        )
        self.assertEqual(resolve("a", [1, 2], server + client)[0][1], {0})
        with patch("intelligence.store.extract", side_effect=AssertionError), patch(
            "intelligence.graph.graph", side_effect=AssertionError
        ):
            self.assertEqual(load(1, "", "a"), server)
            self.assertEqual(resolve("a", [1, 2], server + client)[1][0], {1})
        self.assertFalse(load(1, "", "a", "b"))
        changed = load(2, "def other(): pass", "c")
        self.assertFalse(resolve("a", [1, 2], server + changed)[0])
        self.assertFalse(list(refresh("a", 2, [])))

    def test_break(self):
        base = {"paths": {"/a": {"get": {"responses": {"200": {}}}}}}
        self.assertFalse(list(diff(base, base)))
        self.assertEqual(list(diff(base, {"paths": {}})), ["GET /a removed"])

    def test_sonar(self):
        def handle(req):
            self.assertEqual(req.url.params["pullRequest"], "3")
            return httpx.Response(
                200,
                json={
                    "projectStatus": {"status": "ERROR"},
                    "issues": [{"type": "BUG"}],
                    "paging": {"total": 1},
                },
            )

        with httpx.Client(
            base_url="https://example.test/", transport=httpx.MockTransport(handle)
        ) as c:
            result = sonar(c, "project", "3")
            self.assertEqual(result["gate"], "ERROR")
            self.assertEqual(result["issues"][0]["type"], "BUG")
