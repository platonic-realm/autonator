"""Minimal MCP client over streamable HTTP (standard library only), for trying and testing the server by hand.

  python scripts/mcp_call.py TOOL '{"arg": ...}'      call a tool; images are saved, their paths printed
  python scripts/mcp_call.py --list                    list tools

Environment:
  AUTONATOR_MCP_URL   the server's MCP endpoint (default http://localhost:8765/mcp)
  AUTONATOR_MCP_OUT   folder for returned images and the session id (default ~/.cache/autonator-mcp); use one
                      folder per client when several work at once
The session id is kept so consecutive calls reuse one session; a stale one (server restarted) is replaced.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = os.environ.get("AUTONATOR_MCP_URL", "http://localhost:8765/mcp")
OUT = Path(os.environ.get("AUTONATOR_MCP_OUT") or Path.home() / ".cache" / "autonator-mcp")
SESSION = OUT / "session"
PROTOCOL = "2025-06-18"


def post(msg: dict, sid: str | None = None) -> tuple[dict | None, str | None]:
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "MCP-Protocol-Version": PROTOCOL}
    if sid:
        headers["Mcp-Session-Id"] = sid
    req = urllib.request.Request(URL, json.dumps(msg).encode(), headers)
    with urllib.request.urlopen(req, timeout=1800) as r:
        body = r.read().decode()
        sid = r.headers.get("Mcp-Session-Id", sid)
    if not body.strip():
        return None, sid
    if body.lstrip().startswith("{"):
        return json.loads(body), sid
    # server-sent events: the reply is the message carrying an id
    data = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
    msgs = [json.loads(d) for d in data if d]
    return next((m for m in msgs if "id" in m), msgs[-1] if msgs else None), sid


def session() -> str:
    if SESSION.exists():
        return SESSION.read_text().strip()
    _, sid = post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
        "protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "mcp_call", "version": "0"}}})
    post({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    SESSION.write_text(sid)
    return sid


def call(method: str, params: dict) -> dict:
    for attempt in range(2):
        sid = session()
        try:
            reply, _ = post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, sid)
            return reply
        except urllib.error.HTTPError as e:
            if e.code in (400, 404) and attempt == 0:  # stale session (server restarted)
                SESSION.unlink(missing_ok=True)
                continue
            raise


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "--list":
        for t in call("tools/list", {})["result"]["tools"]:
            print(f"- {t['name']}: {t.get('description', '').splitlines()[0]}")
        return
    name, args = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    reply = call("tools/call", {"name": name, "arguments": args})
    if "error" in reply:
        print("ERROR", reply["error"])
        sys.exit(1)
    result = reply["result"]
    n = len(list(OUT.glob("*.jpg"))) + len(list(OUT.glob("*.png")))
    for c in result.get("content", []):
        if c["type"] == "text":
            print(c["text"])
        elif c["type"] == "image":
            n += 1
            p = OUT / f"{n:04d}_{name}.{'png' if 'png' in c['mimeType'] else 'jpg'}"
            p.write_bytes(base64.b64decode(c["data"]))
            print(p)
    if result.get("isError"):
        sys.exit(1)


if __name__ == "__main__":
    main()
