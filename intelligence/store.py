"""Persistent symbol and outgoing reference lists, keyed by authorized source file."""

import hashlib, json, os, re, sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from .graph import symbols

ROUTE = re.compile(
    r"""@(?:(Get|Post|Put|Patch|Delete)Mapping|\w+\.(get|post|put|patch|delete))\s*\(\s*(?:(?:path|value)\s*=\s*)?["']([^"']+)""",
    re.I,
)
CLIENT = re.compile(
    r"""\b(?:axios|httpx|requests|http|client|this\.http)\.(get|post|put|patch|delete)\s*\(\s*[f]?["'`]+([^"'`]+)""",
    re.I,
)


def endpoint(method, url):
    path = re.sub(r"^https?://[^/]+", "", url.split("?")[0])
    path = re.sub(r"\$?\{[^}]+\}|(?<=/):\w+|(?<=/)\d+(?=/|$)", "{}", path)
    return "HTTP " + method.upper() + " " + path.rstrip("/")


def extract(project, rows):
    nodes = list(symbols(project, rows))
    for node in nodes:
        node["routes"] = []
        node["calls"] = []
    for row in rows:
        for line, body in enumerate(row["text"].splitlines(), row["line"]):
            for m in ROUTE.finditer(body):
                options = [
                    n
                    for n in nodes
                    if n["kind"] not in ("class_definition", "class_declaration")
                    and line - 1 <= n["line"] <= line + 4
                ]
                if options:
                    min(options, key=lambda n: abs(n["line"] - line))["routes"].append(
                        endpoint(m[1] or m[2], m[3])
                    )
            for m in CLIENT.finditer(body):
                options = [n for n in nodes if n["line"] <= line <= n["end"]]
                if options:
                    min(options, key=lambda n: n["end"] - n["line"])["calls"].append(
                        endpoint(m[1], m[2])
                    )
    for n in nodes:
        n["refs"] = sorted(n["refs"])
    return nodes


def refresh(tenant, project, rows):
    folder = Path(os.getenv("AMPERE_GRAPH_DIR", "collections/graph09"))
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = hashlib.sha256(json.dumps([tenant, project]).encode()).hexdigest()
    groups = defaultdict(list)
    for row in rows:
        groups[row["path"]].append(row)
    with closing(sqlite3.connect(folder / (key + ".sqlite"), timeout=20)) as db, db:
        db.execute(
            "create table if not exists files(path text primary key,digest text,adjacency text)"
        )
        db.execute("begin immediate")
        old = dict(db.execute("select path,digest from files"))
        db.executemany(
            "delete from files where path=?", [(p,) for p in old.keys() - groups.keys()]
        )
        for p, parts in groups.items():
            digest = (
                parts[0].get("blob")
                or hashlib.sha256(json.dumps(parts).encode()).hexdigest()
            )
            if old.get(p) != digest:
                data = extract(project, parts)
                db.execute(
                    "insert or replace into files values(?,?,?)",
                    (p, digest, json.dumps(data)),
                )
        for p, data in db.execute("select path,adjacency from files order by path"):
            for n in json.loads(data):
                n["sha"] = groups[p][0]["revision"]
                yield n


def resolve(tenant, ids, nodes):
    """Reuse resolved edges only for an identical, ordered authorized snapshot."""
    from .graph import graph

    folder = Path(os.getenv("AMPERE_GRAPH_DIR", "collections/graph09"))
    scope = hashlib.sha256(json.dumps([tenant, ids]).encode()).hexdigest()
    fingerprint = hashlib.sha256()
    for n in nodes:
        fingerprint.update(
            json.dumps(
                [
                    n["project"],
                    n["path"],
                    n["name"],
                    n["line"],
                    n["blob"],
                    n["refs"],
                    n["routes"],
                    n["calls"],
                ]
            ).encode()
        )
    digest = fingerprint.hexdigest()
    with closing(sqlite3.connect(folder / "edges.sqlite", timeout=20)) as db, db:
        db.execute(
            "create table if not exists graphs(scope text primary key,digest text,edges text)"
        )
        row = db.execute(
            "select edges from graphs where scope=? and digest=?", (scope, digest)
        ).fetchone()
        if row:
            forward, back = defaultdict(set), defaultdict(set)
            for i, j in json.loads(row[0]):
                forward[i].add(j)
                back[j].add(i)
            return forward, back
        forward, back = graph(nodes)
        db.execute(
            "insert or replace into graphs values(?,?,?)",
            (scope, digest, json.dumps([(i, j) for i in forward for j in forward[i]])),
        )
        return forward, back
