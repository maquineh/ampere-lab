"""Invoke from a GitLab push pipeline with a fresh, masked Keycloak token."""
import os
import json
import urllib.request
from urllib.parse import urlparse


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


url = os.environ["AMPERE_URL"].rstrip("/")
target = urlparse(url)
if target.scheme != "https" and not (target.scheme == "http" and target.hostname == "127.0.0.1"):
    raise SystemExit("HTTPS required")
req = urllib.request.Request(url+"/gitlab/sync", data=b"{}", headers={
    "Content-Type": "application/json",
    "Authorization": "Bearer "+os.environ["AMPERE_INDEX_TOKEN"],
    "X-Ampere-Tenant": os.environ["AMPERE_TENANT"],
    "X-Gitlab-Project": os.environ["CI_PROJECT_ID"],
})
with urllib.request.build_opener(NoRedirect()).open(req, timeout=1800) as r:
    result = json.load(r)["result"]
print(json.dumps(result))
if os.getenv("CI_COMMIT_SHA") and result["sha"] != os.environ["CI_COMMIT_SHA"]:
    raise SystemExit("Indexed head differs from this pipeline revision")
