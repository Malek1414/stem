"""stem against other tools that let coding agents message each other, on this computer.

    python bench/compare.py --rivals DIR [--only stem,reason] [--json out.json]

DIR holds checkouts of claude-peers-mcp (after `bun install`) and agmsg, and the released `reason-network` binary.
Every tool runs as it ships, with its defaults, in throwaway home folders. stem and Reason Network run as two
computers would: two identities, two daemons, encrypted. claude-peers and agmsg have no second computer: they
share one local database, which is less work.

deliver   the sender's tool call starts -> the text is in the hands of the receiving agent's client
wake      the sender's tool call starts -> something arrives in the idle Claude Code session on the other side
crash     the receiving side's background process is killed (kill -9) half way through N messages and started
          again: messages the sender was told are accepted or queued, but that never arrive, or arrive twice"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import shutil
import signal
import socket
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {k: v for k, v in os.environ.items() if not re.match(r"CLAUDE|STEM|REASON|AGMSG", k)}
MARK = re.compile(r"mark-(\d+)-end")


class Mcp:
    """A coding agent's side of an MCP server over stdio."""

    def __init__(self, cmd, env, cwd, client="bench", on_note=None):
        self.p = subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.n, self.waiting, self.on_note, self.lock = 0, {}, on_note, threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        self.req("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": client, "version": "1"}})
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _write(self, obj):
        with self.lock:
            self.p.stdin.write(json.dumps(obj) + "\n")

    def _read(self):
        for line in self.p.stdout:
            m = json.loads(line)
            if "id" in m and m["id"] in self.waiting:
                self.waiting.pop(m["id"]).put(m)
            elif self.on_note:
                self.on_note(m)

    def req(self, method, params, timeout=120):
        self.n += 1
        i, q = self.n, queue.Queue()
        self.waiting[i] = q
        self._write({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        return q.get(timeout=timeout)

    def tool(self, name, **args):
        r = self.req("tools/call", {"name": name, "arguments": args})
        res = r.get("result", {})
        text = "\n".join(c.get("text", "") for c in res.get("content", []))
        if "error" in r or res.get("isError"):
            raise RuntimeError(text or str(r.get("error")))
        return text

    def close(self):
        self.p.kill()
        self.p.wait()


class Session:
    """Stands in for the inbox socket of an idle Claude Code session."""

    def __init__(self, path):
        self.path, self.srv = str(path), socket.socket(socket.AF_UNIX)
        self.srv.bind(self.path)
        self.srv.listen(64)
        self.got = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            c, _ = self.srv.accept()
            threading.Thread(target=self._conn, args=(c,), daemon=True).start()

    def _conn(self, c):
        with c, c.makefile() as f:
            for line in f:
                if json.loads(line).get("type") == "user":
                    self.got.put((time.perf_counter(), line))


class Tool:
    pause = (0.02, 0.06)  # between messages; longer for tools that look every few seconds
    crash_wait = 60

    def __init__(self, rivals: Path):
        self.rivals, self.dir = rivals, Path(tempfile.mkdtemp(prefix="bn", dir="/tmp"))
        self.arrived: dict[int, list[float]] = {}
        self.procs = []

    def seen(self, text):
        now = time.perf_counter()
        for m in MARK.findall(text):
            self.arrived.setdefault(int(m), []).append(now)

    def close(self):
        for p in self.procs:
            p.close()
        self.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def stop(self):
        pass


class Stem(Tool):
    name = "stem"

    def env(self, who, **extra):
        return {**CLEAN, "STEM_LINK_HOME": str(self.dir / who), "STEM_LINK_NAME": who, "PYTHONPATH": str(ROOT), **extra}

    def mcp(self, who, **extra):
        m = Mcp([sys.executable, "-m", "link", "mcp"], self.env(who, **extra), str(self.dir))
        self.procs.append(m)
        return m

    def start(self):
        self.a, self.b, self.listen = self.mcp("ana"), self.mcp("ben"), self.mcp("ben")
        self.b.tool("link_join", invite=json.loads(self.a.tool("link_invite"))["invite"])
        self.after = json.loads(self.b.tool("link_status"))["last_seq"]
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        while True:
            try:
                r = self.listen.req("tools/call", {"name": "link_wait", "arguments": {"after": self.after, "timeout_seconds": 60}})
                for c in r["result"]["content"]:
                    self.seen(c["text"])
                    self.after = max([self.after, *map(int, re.findall(r'"seq": ?(\d+)', c["text"]))])
            except queue.Empty:
                return
            except Exception:
                time.sleep(0.2)

    def send(self, text):
        self.a.tool("link_send", peer="ben", text=text)

    def wake_on(self, session):
        self.listen.close()  # what was read elsewhere does not wake anyone
        home = self.dir / "ben"
        (home / "notified.json").write_text("0")
        self.mcp("ben", CLAUDE_CODE_MESSAGING_SOCKET=session.path,
                 STEM_NOTIFY=str(ROOT / "plugins/stem/scripts/notify.py")).tool("link_status")

    def kill(self):
        pid = subprocess.run(["lsof", "-t", str(self.dir / "ben/daemon.lock")], capture_output=True, text=True).stdout
        os.kill(int(pid.split()[0]), signal.SIGKILL)

    def revive(self):
        subprocess.run([sys.executable, "-m", "link", "ensure"], env=self.env("ben"), capture_output=True)

    def stop(self):
        for who in ("ana", "ben"):
            subprocess.run([sys.executable, "-m", "link", "stop"], env=self.env(who), capture_output=True)


class Reason(Tool):
    """It refuses more than 12 messages in 10 minutes between two sessions (a guard against loops), so the
    messages go to many receiving sessions, 10 each: this measures its speed, not its limit. It also delivers
    at most 60 a minute from one machine and queues the rest, so keep -n at 60 or below."""
    name = "reason"
    sessions = 14

    def env(self, who, **extra):
        fake = self.dir / "bin"
        if not fake.exists():  # nothing may open a browser or show a real notification
            fake.mkdir()
            for n in ("open", "osascript"):
                (fake / n).write_text("#!/bin/sh\n")
                (fake / n).chmod(0o755)
        return {**CLEAN, "HOME": str(self.dir / "home"), "PATH": f"{fake}:{CLEAN['PATH']}", "CLAUDE_CONFIG_DIR": str(self.dir / "claude"),
                "REASON_NETWORK_HOME": str(self.dir / who), "REASON_NETWORK_MACHINE": who, "DO_NOT_TRACK": "1",
                **{f"REASON_NETWORK_{k}": "1" for k in ("NO_MDNS", "NO_SERVICE", "NO_UPDATE", "NO_TRAY")}, **extra}

    def cli(self, who, *args):
        r = subprocess.run([str(self.rivals / "reason-network"), *args], env=self.env(who), capture_output=True, text=True, timeout=90)
        return r.stdout + r.stderr

    def mcp(self, who, client, **extra):
        cwd = self.dir / f"{who}-{client}-{len(self.procs)}"
        cwd.mkdir()
        m = Mcp([str(self.rivals / "reason-network"), "mcp"], self.env(who, **extra), str(cwd), client)
        self.procs.append(m)
        return m

    def addresses(self):
        text = self.a.tool("list_team")
        return ["ben/" + f for f in re.findall(r"^\s+(ben-\S+)", text, re.M)], text

    def start(self):
        (self.dir / "home").mkdir()
        self.cli("ana", "init", "bench", "--as", "ana", "--no-setup")
        link = re.search(r"(https://\S+#rn1-\S+)", self.cli("ana", "link"))[1]
        self.cli("ben", "join", link, "--as", "ben", "--no-setup")
        self.a = self.mcp("ana", "bench-a")
        receivers = [self.mcp("ben", f"bench-b{i}") for i in range(self.sessions)]
        for b in receivers:
            b.tool("check_inbox")
        for _ in range(60):
            self.all, text = self.addresses()
            if len(self.all) == self.sessions:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("ben does not show up: " + text)
        self.sent, self.to = 0, None
        for b in receivers:
            threading.Thread(target=self._listen, args=(b,), daemon=True).start()
        time.sleep(1)

    def _listen(self, b):
        while True:
            try:
                self.seen(b.tool("check_inbox", wait_secs=30))
            except queue.Empty:
                return
            except Exception:
                time.sleep(0.2)

    def send(self, text):
        to = self.to or self.all[self.sent // 10]
        self.sent += 1
        r = self.a.tool("send_message", to=to, message=text)
        if re.search(r"refused|rate|limit|not sent", r, re.I) and not re.search(r"deliver|queued|sent", r, re.I):
            raise RuntimeError(r)

    def wake_on(self, session):
        m = self.mcp("ben", "claude-code", CLAUDE_CODE_MESSAGING_SOCKET=session.path, CLAUDE_CODE_SESSION_ID="11111111-2222-3333-4444-555555555555", CLAUDECODE="1")
        m.tool("list_team")
        time.sleep(3)
        self.to = next(a for a in self.addresses()[0] if a not in self.all)

    def kill(self):
        out = subprocess.run(["lsof", "-t", "-c", "reason", "-a", "+D", str(self.dir / "ben")], capture_output=True, text=True).stdout
        mine = {m.p.pid for m in self.procs}
        pids = [int(p) for p in out.split() if int(p) not in mine]
        assert pids, "no daemon found"
        for p in pids:
            os.kill(p, signal.SIGKILL)

    def revive(self):
        self.cli("ben", "who")

    def stop(self):
        for who in ("ana", "ben"):
            self.cli(who, "stop")


class ClaudePeers(Tool):
    name = "claude-peers"
    pause = (0.0, 1.0)
    port = "17899"

    def env(self):
        return {**CLEAN, "CLAUDE_PEERS_PORT": self.port, "CLAUDE_PEERS_DB": str(self.dir / "p.db"), "HOME": str(self.dir)}

    def mcp(self, on_note=None):
        m = Mcp(["bun", str(self.rivals / "claude-peers-mcp/server.ts")], self.env(), str(self.dir), on_note=on_note)
        self.procs.append(m)
        return m

    def start(self):
        self.b = self.mcp(lambda m: "channel" in m.get("method", "") and self.seen(m["params"]["content"]))
        self.a = self.mcp()
        time.sleep(2)
        self.to = re.search(r"ID: (\w+)", self.a.tool("list_peers", scope="machine"))[1]

    def send(self, text):
        r = self.a.tool("send_message", to_id=self.to, message=text)
        if "sent" not in r.lower():
            raise RuntimeError(r)

    def _pid(self):
        return subprocess.run(["lsof", "-t", f"-iTCP:{self.port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()

    def kill(self):
        os.kill(int(self._pid()[0]), signal.SIGKILL)

    def revive(self):
        subprocess.Popen(["bun", str(self.rivals / "claude-peers-mcp/broker.ts")], env=self.env(), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        for p in self._pid():
            os.kill(int(p), signal.SIGKILL)


class Agmsg(Tool):
    name = "agmsg"
    pause = (0.0, 5.0)

    def sh(self, script, *args, **kw):
        return subprocess.run([str(self.dir / ".agents/skills/agmsg/scripts" / script), *args], env=self.env, cwd=self.dir / "ben",
                              capture_output=True, text=True, **kw)

    def start(self):
        self.env = {**CLEAN, "HOME": str(self.dir)}
        (self.dir / "ana").mkdir()
        (self.dir / "ben").mkdir()
        subprocess.run([str(self.rivals / "agmsg/install.sh"), "--cmd", "agmsg"], env=self.env, cwd=self.rivals / "agmsg",
                       capture_output=True, stdin=subprocess.DEVNULL)
        for who in ("ana", "ben"):
            r = self.sh("join.sh", "bench", who, "claude-code", str(self.dir / who))
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
        self.revive()
        time.sleep(6)

    def revive(self):
        self.w = subprocess.Popen([str(self.dir / ".agents/skills/agmsg/scripts/watch.sh"), "sess-1", str(self.dir / "ben"), "claude-code"],
                                  env=self.env, cwd=self.dir / "ben", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        threading.Thread(target=lambda out: [self.seen(x) for x in out], args=(self.w.stdout,), daemon=True).start()

    def send(self, text):
        r = self.sh("send.sh", "bench", "ana", "ben", text)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)

    def kill(self):
        os.killpg(self.w.pid, signal.SIGKILL)

    def stop(self):
        try:
            self.kill()
        except ProcessLookupError:
            pass


def ms(values):
    v = sorted(values)
    return {"n": len(v), "median_ms": round(st.median(v) * 1000, 1), "p95_ms": round(v[min(len(v) - 1, int(len(v) * 0.95))] * 1000, 1)}


def deliver(tool, n, rnd):
    start = {}
    for i in range(n):
        start[i] = time.perf_counter()
        tool.send(f"mark-{i}-end")
        time.sleep(rnd.uniform(*tool.pause))
    end = time.time() + 20
    while len([i for i in start if i in tool.arrived]) < n and time.time() < end:
        time.sleep(0.05)
    got = [tool.arrived[i][0] - start[i] for i in start if i in tool.arrived]
    return {**ms(got), "missing": n - len(got)}


def wake(tool, n):
    if not hasattr(tool, "wake_on"):
        return None
    s = Session(tool.dir / "s.sock")
    tool.wake_on(s)
    time.sleep(2)
    got = []
    for i in range(n):
        while not s.got.empty():
            s.got.get()
        t = time.perf_counter()
        tool.send(f"wake {i}")
        try:
            got.append(s.got.get(timeout=15)[0] - t)
        except queue.Empty:
            pass
        time.sleep(1.5)
    return {**ms(got), "missing": n - len(got)} if got else {"n": 0, "missing": n}


def crash(tool, n):
    ok, refused, why = [], 0, ""
    for i in range(1000, 1000 + n):
        if i == 1000 + n // 2:
            tool.kill()
        if i == 1000 + n // 2 + 10:
            threading.Thread(target=tool.revive, daemon=True).start()
        try:
            tool.send(f"mark-{i}-end")
            ok.append(i)
        except Exception as e:
            refused += 1
            why = str(e)[:120]
    end = time.time() + tool.crash_wait
    while any(i not in tool.arrived for i in ok) and time.time() < end:
        time.sleep(0.1)
    time.sleep(3)
    return {"accepted": len(ok), "refused_with_error": refused, "lost": sum(i not in tool.arrived for i in ok),
            "twice": sum(len(tool.arrived.get(i, [])) > 1 for i in ok), **({"error": why} if why else {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rivals", type=Path, required=True)
    ap.add_argument("--only", default="stem,reason,claude-peers,agmsg")
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = {}
    for cls in (Stem, Reason, ClaudePeers, Agmsg):
        if cls.name not in a.only.split(","):
            continue
        r = {}
        for what, f in (("deliver", lambda t: deliver(t, a.n if t.pause[1] < 2 else a.n // 3, random.Random(7))),
                        ("crash", lambda t: crash(t, 60)), ("wake", lambda t: wake(t, 10))):
            tool = cls(a.rivals.resolve())  # a fresh start each time
            try:
                tool.start()
                r[what] = f(tool)
            except Exception as e:
                r[what] = {"failed": repr(e)[:300]}
            finally:
                tool.close()
            print(cls.name, what, json.dumps(r[what]), flush=True)
        out[cls.name] = r
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
