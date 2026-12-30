"""GitLab MR job: compare OpenAPI JSON and read SonarQube's completed analysis."""

import json, os, re, subprocess, sys
from pathlib import Path
import httpx


def operations(doc):
    if not isinstance(doc.get("paths"), dict):
        raise ValueError("Expected OpenAPI paths")
    return {
        (path, method): op
        for path, entry in doc["paths"].items()
        for method, op in entry.items()
        if method
        in ("get", "put", "patch", "post", "delete", "head", "options", "trace")
    }


def diff(base, head):
    current = operations(head)
    for key, old in operations(base).items():
        label = key[1].upper() + " " + key[0]
        if key not in current:
            yield label + " removed"
            continue
        new = current[key]
        for code in old.get("responses", {}):
            if code.startswith("2") and code not in new.get("responses", {}):
                yield label + " lost " + code

        def required(op):
            return {
                (p["in"], p["name"])
                for p in op.get("parameters", [])
                if p.get("required") and "name" in p
            }

        for loc, name in sorted(required(new) - required(old)):
            yield f"{label} requires {loc} {name}"
        if new.get("requestBody", {}).get("required") and not old.get(
            "requestBody", {}
        ).get("required"):
            yield label + " requires body"
    schemas = head.get("components", {}).get("schemas", {})
    for name, old in base.get("components", {}).get("schemas", {}).items():
        if name not in schemas:
            yield name + " removed"
            continue
        props = schemas[name].get("properties", {})
        for field, spec in old.get("properties", {}).items():
            if field not in props or props[field].get("type") != spec.get("type"):
                yield name + "." + field + " removed or changed type"


def sonar(client, key, mr):
    def get(path, params):
        res = client.get(path, params=params)
        res.raise_for_status()
        return res.json()

    gate = get("api/qualitygates/project_status", dict(projectKey=key, pullRequest=mr))[
        "projectStatus"
    ]["status"]
    issues = get(
        "api/issues/search",
        dict(
            componentKeys=key,
            pullRequest=mr,
            resolved="false",
            types="VULNERABILITY,BUG,CODE_SMELL",
            ps=100,
        ),
    )
    return {
        "gate": gate,
        "total": issues["paging"]["total"],
        "issues": [
            {k: i.get(k) for k in ("rule", "severity", "type", "component", "line")}
            for i in issues["issues"]
        ],
    }


def main():
    sha = os.environ["CI_MERGE_REQUEST_DIFF_BASE_SHA"]
    if not re.fullmatch("[0-9a-f]{40,64}", sha):
        raise ValueError("Invalid base SHA")
    path = os.getenv("AMPERE_SPEC", "openapi.json")
    old = json.loads(subprocess.check_output(["git", "show", sha + ":" + path]))
    new = json.loads(Path(path).read_bytes()) if Path(path).is_file() else {"paths": {}}
    report = {"breaking": list(diff(old, new))}
    if os.getenv("SONAR_HOST_URL"):
        url = os.environ["SONAR_HOST_URL"]
        if not url.startswith("https://"):
            raise ValueError("Use HTTPS")
        with httpx.Client(
            base_url=url.rstrip("/") + "/",
            auth=(os.environ["SONAR_TOKEN"], ""),
            trust_env=False,
            timeout=30,
        ) as c:
            report["sonar"] = sonar(
                c, os.environ["SONAR_PROJECT_KEY"], os.environ["CI_MERGE_REQUEST_IID"]
            )
    Path("ampere-review.json").write_text(json.dumps(report, indent=2))
    return int(
        bool(report["breaking"]) or report.get("sonar", {}).get("gate", "OK") != "OK"
    )


if __name__ == "__main__":
    sys.exit(main())
