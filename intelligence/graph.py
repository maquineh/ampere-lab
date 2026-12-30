from collections import defaultdict
from functools import lru_cache
from tree_sitter_language_pack import get_parser
from .download import ROOT
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LANG = {
    "rs": "rust",
    "java": "java",
    "py": "python",
    "ts": "typescript",
    "js": "javascript",
}
DECL = set(
    "class_definition class_declaration interface_declaration struct_item function_definition function_item function_declaration method_definition method_declaration constructor_declaration".split()
)


def symbols(project, rows):
    files = defaultdict(list)
    for m in rows:
        if m["path"].split(".")[-1] in LANG:
            files[m["path"]].append(m)
    for path, parts in files.items():
        lines = []
        for m in sorted(parts, key=lambda m: m["line"]):
            lines.extend([""] * (m["line"] - 1 - len(lines)))
            lines.extend(m["text"].split("\n"))
        tree = get_parser(LANG[path.split(".")[-1]]).parse("\n".join(lines).encode())
        stack = [(tree.root_node, None)]
        while stack:
            node, owner = stack.pop()
            name = node.child_by_field_name("name")
            if node.type in DECL and name:
                first = node.start_point.row
                owner = dict(
                    project=project,
                    path=path,
                    sha=parts[0]["revision"],
                    blob=parts[0].get("blob"),
                    line=first + 1,
                    end=node.end_point.row + 1,
                    name=name.text.decode(),
                    kind=node.type,
                    refs=set(),
                    text="\n".join(
                        lines[first : min(first + 24, node.end_point.row + 1)]
                    )[:1800],
                )
                yield owner
            elif owner and node.type in (
                "identifier",
                "type_identifier",
                "property_identifier",
                "field_identifier",
            ):
                ref = node.text.decode()
                if ref != owner["name"]:
                    owner["refs"].add(ref)
            stack.extend((child, owner) for child in reversed(node.named_children))


def graph(nodes):
    names = defaultdict(list)
    for i, n in enumerate(nodes):
        names[n["name"]].append(i)
        for route in n.get("routes", []):
            names[route].append(i)
    forward = defaultdict(set)
    back = defaultdict(set)
    for i, n in enumerate(nodes):
        for ref in sorted(set(n["refs"]).union(n.get("calls", []))):
            if len(names.get(ref, ())) > 16:
                continue
            for j in names.get(ref, ()):
                forward[i].add(j)
                back[j].add(i)
    return forward, back


def expand(nodes, seeds, impact=False, limit=40, edges=None):
    forward, back = edges or graph(nodes)
    seen = {}
    queue = [(i, None, 0) for i in seeds]
    for i, parent, depth in queue:
        if i in seen:
            continue
        seen[i] = dict(nodes[i], via=parent, depth=depth, id=i)
        del seen[i]["refs"]
        if len(seen) >= limit:
            break
        if depth < 2:
            neighbors = back[i] if impact else back[i] | forward[i]
            queue.extend((j, i, depth + 1) for j in sorted(neighbors) if j not in seen)
    return list(seen.values())


@lru_cache(maxsize=1)
def model():
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.enable_padding()
    return tok, ort.InferenceSession(
        str(ROOT / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
    )


def rerank(question, items):
    if not items:
        return []
    tok, session = model()
    enc = tok.encode_batch([(question, n["text"]) for n in items])
    logits = session.run(
        None,
        {
            key: np.asarray([getattr(e, attr) for e in enc], dtype=np.int64)
            for key, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        },
    )[0]
    for n, score in zip(items, logits.flatten(), strict=True):
        n["logit"] = float(score)
    return sorted(items, key=lambda x: -x["logit"])
