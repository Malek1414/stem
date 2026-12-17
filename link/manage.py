"""Starting, updating and checking the daemon of this machine."""
from __future__ import annotations

import asyncio
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .daemon import call
from .state import DEFAULT_HOME

NOT_RUNNING = (FileNotFoundError, ConnectionRefusedError, ConnectionResetError)


def _v(version: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in (version or "0").split(".") if x.isdigit())


def service() -> tuple[Path, list[str]] | None:
    """The login service, if installed: its file and the command that starts it."""
    if platform.system() == "Darwin":
        f = Path.home() / "Library/LaunchAgents/com.stem.link.plist"
        cmd = ["launchctl", "kickstart", f"gui/{os.getuid()}/com.stem.link"]
    else:
        f = Path.home() / ".config/systemd/user/stem-link.service"
        cmd = ["systemctl", "--user", "start", "stem-link"]
    return (f, cmd) if f.exists() else None


async def _status(home: Path) -> dict | None:
    try:
        return await call({"cmd": "status"}, home, timeout=10)
    except NOT_RUNNING:
        return None


async def _wait(home: Path, up: bool, seconds: float) -> dict | None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        s = await _status(home)
        if bool(s) == up:
            return s
        await asyncio.sleep(0.2)
    return None


def _spawn(home: Path) -> None:
    name = os.environ.get("STEM_LINK_NAME") or os.environ.get("USER") or "me"
    args = [sys.executable, "-m", "link", "run"]
    if not (home / "settings.json").exists():
        args += ["--mode", "relay", "--name", name]
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(home / "daemon.log", "ab") as out:
        subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
                         env={**os.environ, "STEM_LINK_HOME": str(home)})


async def stop(home: Path) -> bool:
    """Stop the daemon and wait until it is gone. False if it did not stop. (A login service starts it again.)"""
    await call({"cmd": "shutdown"}, home)
    await _wait(home, up=False, seconds=10)
    return await _status(home) is None


async def ensure(home: Path) -> dict:
    """A running daemon that is at least this version. Returns its status."""
    svc = service() if home == DEFAULT_HOME else None
    s = await _status(home)
    if s and _v(s.get("version")) < _v(__version__) and s.get("version") and not s.get("pinned"):
        script = os.environ.get("STEM_LINK_SH")
        if svc and script:  # the service starts this copy, which names the version to run
            shutil.copy(script, Path.home() / ".stem/bin/link.sh")
        await stop(home)
        s = None
    if s:
        return s
    if svc:
        await asyncio.to_thread(subprocess.run, svc[1], capture_output=True)
        s = await _wait(home, up=True, seconds=20)
    if not s:
        _spawn(home)
        s = await _wait(home, up=True, seconds=20)
    if not s:
        raise RuntimeError(f"the link daemon does not start: see {home / 'daemon.log'}")
    return s


async def doctor(home: Path) -> list[tuple[bool, str]]:
    """(fine or not, what) for everything that has to work."""
    out = []
    s = await _status(home)
    if not s:
        return [(False, "the daemon is not running: run /stem:link-setup, or `stem ensure`")]
    out.append((True, f"daemon running as {s['name']}, id {s['id'][:10]}"))
    v = s.get("version")
    out.append((v == __version__, f"daemon version {v or 'before 0.3'}" + (
        "" if v == __version__ else f", this is {__version__}: run /stem:link-setup once")))
    svc = service() if home == DEFAULT_HOME else None
    out.append((svc is not None, "starts at login" if svc else
                "does not start at login: /stem:link-setup changes that"))
    if s["mode"] == "relay":
        out.append((bool(s.get("online")), "reachable through a relay" if s.get("online") else
                    "no relay reached: check the internet connection or a firewall"))
    else:
        out.append((True, "direct connections only (mode p2p)"))
    out.append((bool(s.get("wake")), "an idle session is woken by new messages" if s.get("wake") else
                "waking idle sessions is off (`stem wake on`)"))
    peers = [p for p in await call({"cmd": "peers"}, home) if not p["revoked"]]

    async def check(p):
        try:
            r = await asyncio.wait_for(call({"cmd": "ping", "peer": p["id"], "n": 3}, home), 25)
            path = next((x["kind"] for x in r["paths"] if x["selected"]), "?")
            return True, f"{p['name']}: online, {r['median_ms']:.0f} ms, {path}"
        except Exception as e:
            return None, f"{p['name']}: not reachable now ({str(e) or type(e).__name__})"

    out += await asyncio.gather(*(check(p) for p in peers)) or [(True, "no peers yet")]
    if s.get("waiting_to_send"):
        out.append((None, f"{s['waiting_to_send']} messages wait for someone offline"))
    return out
