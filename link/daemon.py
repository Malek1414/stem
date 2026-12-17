"""The link daemon: runs one Node and serves a local control socket for the CLI and the MCP server.

The control socket is a Unix socket in the node's home folder (mode 0600, owner only). One JSON request
per line, one JSON response per line."""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import __version__, cards
from .node import Node
from .state import DEFAULT_HOME, State


def control_path(home: Path = DEFAULT_HOME) -> Path:
    return Path(home) / "control.sock"


class AlreadyRunning(RuntimeError):
    def __init__(self, text: str, stopping: bool):
        super().__init__(text)
        self.stopping = stopping  # it is on its way out: worth waiting for


class Daemon:
    def __init__(self, home: Path = DEFAULT_HOME, bind: str = "0.0.0.0:0", name: str | None = None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Two daemons with one identity would take each other's messages.
        self.lock = open(self.home / "daemon.lock", "a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.seek(0)
            stopping = self.lock.read() == "stopping"
            self.lock.close()
            raise AlreadyRunning(f"a link daemon already runs for {self.home}", stopping) from None
        self.lock.truncate(0)
        self.changed = asyncio.Condition()
        self.stop = asyncio.Event()
        self.started = time.time()
        self.tasks: set[asyncio.Task] = set()
        self.node = Node(State(self.home, name=name), bind=bind, on_event=self._notify)

    def _notify(self, entry: dict) -> None:
        async def wake():
            async with self.changed:
                self.changed.notify_all()
        task = asyncio.get_running_loop().create_task(wake())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def wait(self, after: int, timeout: float) -> list[dict]:
        """Long-poll: return inbox entries after `after`, waiting up to `timeout` seconds for one."""
        new = self.node.state.inbox(after)
        if new or timeout <= 0:
            return new
        try:
            async with self.changed:
                await asyncio.wait_for(self.changed.wait_for(lambda: bool(self.node.state.inbox(after))), timeout)
        except asyncio.TimeoutError:
            pass
        return self.node.state.inbox(after)

    async def handle(self, req: dict):
        n, cmd = self.node, req.get("cmd")
        if cmd == "status":
            s = n.state.settings
            return {"name": s["name"], "id": n.id, "mode": s["mode"], "ticket": n.ticket(),
                    "peers": len([p for p in n.state.peers().values() if not p["revoked"]]),
                    "waiting_for_approval": len(n.state.approvals()),
                    "waiting_to_send": len(n.state.outbox()), "version": __version__, "online": n.online,
                    "wake": bool(s.get("wake", True)), "last_seq": n.state.last_seq(),
                    "uptime_s": round(time.time() - self.started), "pinned": bool(os.environ.get("STEM_SRC"))}
        if cmd == "shutdown":
            self.stop.set()
            return {"stopping": True}
        if cmd == "wake":
            n.state.settings["wake"] = bool(req["on"])
            n.state.save_settings()
            return {"wake": n.state.settings["wake"]}
        if cmd == "ping":
            return await n.ping(req["peer"], int(req.get("n", 10)))
        if cmd == "paths":
            return n.paths(req["peer"])
        if cmd == "invite":
            return {"invite": n.make_invite(req.get("role", "peer"), req.get("scopes"), float(req.get("ttl_hours", 72)))}
        if cmd == "join":
            return await n.join(req["invite"], bool(req.get("own_machine")))
        if cmd == "cancel_invite":
            return n.cancel_invite(req["invite"])
        if cmd == "peers":
            return list(n.state.peers().values())
        if cmd == "revoke":
            return {"revoked": await n.revoke(req["peer"])}
        if cmd == "send":
            return await n.send_text(req["peer"], req["text"], req.get("context_id", ""))
        if cmd == "card":
            return await n.send_card(req["peer"], cards.TaskCard.from_dict(req["card"]))
        if cmd == "progress":
            return await n.send_progress(req["peer"], req["card_id"], req["kind"], req.get("text", ""), req.get("data"))
        if cmd == "inbox":
            return n.state.inbox(int(req.get("after", 0)), int(req.get("limit", 200)))
        if cmd == "wait":
            return await self.wait(int(req.get("after", 0)), float(req.get("timeout", 60)))
        if cmd == "approvals":
            return n.state.approvals()
        if cmd == "approve":
            return await n.approve(req["card_id"])
        if cmd == "deny":
            await n.deny(req["card_id"], req.get("reason", ""))
            return {"denied": req["card_id"]}
        if cmd == "ws_append":
            return await n.ws_append(req["ws"], req.get("kind", "note"), req.get("body"), req.get("host"))
        if cmd == "ws_read":
            return await n.ws_read(req["ws"], int(req.get("after", 0)), req.get("host"))
        raise ValueError(f"unknown command {cmd}")

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while line := await reader.readline():
                try:
                    res = {"ok": True, "result": await self.handle(json.loads(line))}
                except Exception as e:
                    res = {"ok": False, "error": str(e) or e.__class__.__name__}
                writer.write((json.dumps(res, ensure_ascii=False) + "\n").encode())
                await writer.drain()
        except (ConnectionError, ValueError) as e:  # the client went away, or a line over the limit
            print(f"control client: {e!r}", file=sys.stderr)
        finally:
            writer.close()

    async def serve(self) -> None:
        await self.node.start()
        sock = control_path(self.home)
        sock.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(self._client, path=str(sock), limit=4 << 20)
        os.chmod(sock, 0o600)  # the folder around it is private already
        for sig in (signal.SIGTERM, signal.SIGINT):
            asyncio.get_running_loop().add_signal_handler(sig, self.stop.set)
        print(json.dumps({"listening": str(sock), "id": self.node.id, "version": __version__}), flush=True)
        try:
            await self.stop.wait()
            self.lock.write("stopping")
            self.lock.flush()
            await asyncio.sleep(0.1)  # the answer to `shutdown` still goes out
        finally:
            server.close()
            sock.unlink(missing_ok=True)
            await self.node.close()
            self.lock.close()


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
