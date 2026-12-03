"""autonator MCP server: annotation tools for an LLM agent, over streamable HTTP, plus a read-only web view.

Run (on a GPU node):  python -m autonator.server --root <tasks dir> --port 8765 --host 0.0.0.0
MCP endpoint: http://<host>:8765/mcp ; web view: http://<host>:8765/

The server has no authentication and its tools read and write files with the server's permissions: keep it on
localhost or on a trusted network, and reach it through an SSH tunnel (see deploy/README.md).
"""
from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

# importing the tool modules registers their tools and routes on the server
from autonator.server import critics, datasets, drawing, labels, learning, recipes, segmentation, tasks, web  # noqa: F401
from autonator.server.core import configure, mcp


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="autonator-server", description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("AUTONATOR_ROOT"),
                    help="folder holding the tasks (default: $AUTONATOR_ROOT)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("AUTONATOR_PORT", "8765")))
    ap.add_argument("--host", default=os.environ.get("AUTONATOR_HOST", "127.0.0.1"),
                    help="interface to listen on (default 127.0.0.1; 0.0.0.0 on a cluster node reached by a tunnel)")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if not a.root:
        raise SystemExit("give --root or set AUTONATOR_ROOT")
    configure(Path(a.root))
    n = recipes.load_saved_recipes()
    import uvicorn
    app = mcp.streamable_http_app(host="127.0.0.1", max_request_body_size=64 * 1024 * 1024)
    print(f"autonator MCP on {socket.gethostname()}:{a.port} (MCP at /mcp, web view at /); {n} recipes", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
