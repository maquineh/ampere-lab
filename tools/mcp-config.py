"""Print per-client snippets with absolute paths. Never read the token."""

from pathlib import Path
import sys, json, argparse

p = argparse.ArgumentParser()
p.add_argument("client", choices=["codex", "claude", "opencode"])
p.add_argument("tenant")
p.add_argument("token_file", type=Path)
args = p.parse_args()
cmd = sys.executable
argv = [str(Path(__file__).with_name("code_mcp.py").resolve())]
env = dict(
    AMPERE_TENANT=args.tenant, AMPERE_READ_TOKEN_FILE=str(args.token_file.resolve())
)
if args.client == "codex":
    print("[mcp_servers.ampere]")
    print("command =", json.dumps(cmd, ensure_ascii=False))
    print("args =", json.dumps(argv, ensure_ascii=False))
    print("[mcp_servers.ampere.env]")
    for k, v in env.items():
        print(k, "=", json.dumps(v, ensure_ascii=False))
else:
    cfg = (
        {
            "mcp": {
                "ampere": {
                    "type": "local",
                    "command": [cmd] + argv,
                    "environment": env,
                    "enabled": True,
                }
            }
        }
        if args.client == "opencode"
        else {"mcpServers": {"ampere": {"command": cmd, "args": argv, "env": env}}}
    )
    print(json.dumps(cfg, indent=2))
