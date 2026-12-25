"""Client side of the daemon's control socket: all the CLI and the MCP server need. Kept free of the node's
dependencies (iroh, a2a, protobuf), which cost more to import than a whole request takes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

DEFAULT_HOME = Path.home() / ".stem" / "link"


def control_path(home: Path = DEFAULT_HOME) -> Path:
    return Path(home) / "control.sock"


async def call(req: dict, home: Path = DEFAULT_HOME, timeout: float = 120):
    """Send one control request to a running daemon."""
    reader, writer = await asyncio.open_unix_connection(str(control_path(home)), limit=16 << 20)
    try:
        writer.write((json.dumps(req) + "\n").encode())
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout)
        if not line:
            raise ConnectionResetError("the link daemon stopped")
        res = json.loads(line)
    finally:
        writer.close()
    if not res["ok"]:
        raise RuntimeError(res["error"])
    return res["result"]
