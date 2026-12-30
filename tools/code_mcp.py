"""Local stdio bridge. The caller cannot supply credentials or choose a destination."""

from mcp.server.fastmcp import FastMCP
from pathlib import Path
import os, httpx

mcp = FastMCP("Ampere Lab")


def query(op, projects, text):
    token = Path(os.environ["AMPERE_READ_TOKEN_FILE"]).read_text().strip()
    with httpx.Client(timeout=180, trust_env=False) as c:
        r = c.post(
            "http://127.0.0.1:8090/" + op,
            headers={
                "Authorization": "Bearer " + token,
                "X-Ampere-Tenant": os.environ["AMPERE_TENANT"],
            },
            json={"projects": projects, "text": text},
        )
        r.raise_for_status()
        return r.json()


@mcp.tool()
def code_search(projects: list[int], text: str) -> dict:
    """Find authorized source excerpts with neural reranking."""
    return query("rank", projects, text)


@mcp.tool()
def code_impact(projects: list[int], symbol: str) -> dict:
    """Find potential callers of an exact symbol, including HTTP connections."""
    return query("impact", projects, symbol)


@mcp.tool()
def code_ask(projects: list[int], question: str) -> dict:
    """Ask local Ollama about authorized source with references."""
    return query("ask", projects, question)


if __name__ == "__main__":
    mcp.run(transport="stdio")
