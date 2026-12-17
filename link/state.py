"""On-disk state of one link node: its key, settings, peers, inbox, outbox, approvals and workspaces.

Identity is the node's iroh secret key (Ed25519). Every iroh connection proves which endpoint id is on
the other end, so a peer is simply an endpoint id we have accepted, with scopes and a revoked flag.

Everything but the key and the settings is in link.db (SQLite, WAL): a write is either there completely or
not at all, also when the daemon is killed. State of versions before 0.3 (JSON files) is imported once; the
old files stay where they are."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path

import iroh

DEFAULT_HOME = Path.home() / ".stem" / "link"
SCOPES = ("message", "request", "workspace")  # request = send task cards that run on this machine
OUTBOX_MAX = 200  # waiting messages per peer
SEEN_MAX = 20_000  # message ids remembered, so a message that is sent again is stored once
INBOX_MAX = 20_000  # older entries are dropped
APPROVALS_MAX = 50  # waiting cards per peer
WS_MAX = 20_000  # entries per workspace
PAGE = 200  # most entries returned at once

SCHEMA = """
CREATE TABLE IF NOT EXISTS peers (id TEXT PRIMARY KEY, data TEXT NOT NULL, last_seen REAL);
CREATE TABLE IF NOT EXISTS nonces (nonce TEXT PRIMARY KEY, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (n INTEGER PRIMARY KEY AUTOINCREMENT, mid TEXT UNIQUE NOT NULL,
    peer TEXT NOT NULL, params TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS seen (n INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS inbox (seq INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, peer TEXT, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS workspaces (ws TEXT NOT NULL, seq INTEGER NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (ws, seq)) WITHOUT ROWID;
"""


def clean_name(name: str) -> str:
    """A name chosen by the other side: printable, one line, short."""
    return re.sub(r"[^\w .@-]", "", str(name)).strip()[:40] or "peer"


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


class State:
    def __init__(self, home: Path = DEFAULT_HOME, name: str | None = None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        os.chmod(self.home, 0o700)
        key = self.home / "secret.key"
        if not key.exists():
            with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as fh:
                fh.write(iroh.SecretKey.generate().to_bytes())
        self.secret = iroh.SecretKey.from_bytes(key.read_bytes())
        self.id = str(self.secret.public())
        self.settings = {"name": name or "me", "mode": "p2p", "relay_url": None, "wake": True}
        path = self.home / "settings.json"
        if path.exists():
            self.settings.update(json.loads(path.read_text()))
        if name:
            self.settings["name"] = name
        self.save_settings()
        self.db = sqlite3.connect(self.home / "link.db", isolation_level=None, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")  # on disk before the sender hears "delivered"
        new = not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='inbox'").fetchone()
        if new:
            with self.tx():
                for stmt in SCHEMA.split(";"):
                    self.db.execute(stmt)
                self._import_json()

    def close(self) -> None:
        self.db.close()

    def tx(self) -> "_Tx":
        """Everything written inside is stored together or not at all. May be nested."""
        return _Tx(self.db)

    def save_settings(self) -> None:
        path = self.home / "settings.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.settings, indent=1, ensure_ascii=False))
        os.replace(tmp, path)

    def _import_json(self) -> None:
        def load(fname, default):
            p = self.home / fname
            return json.loads(p.read_text()) if p.exists() else default

        for p in load("peers.json", {}).values():
            self._put_peer(p)
        for nonce in load("used_nonces.json", []):
            self.use_nonce(nonce)
        for m in load("outbox.json", []):
            self._outbox_put(m["peer"], m["params"], m["ts"])
        for key in load("seen.json", []):
            self.db.execute("INSERT OR IGNORE INTO seen (key) VALUES (?)", (key,))
        for cid, entry in load("approvals.json", {}).items():
            self.set_approval(cid, entry)
        log = self.home / "inbox.jsonl"
        for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
            try:
                e = json.loads(line)
                self.db.execute("INSERT OR IGNORE INTO inbox (seq, data) VALUES (?, ?)", (e.pop("seq"), _dump(e)))
            except (ValueError, KeyError):
                continue  # a line cut off by a crash of the old version
        last = load("seq.json", 0)  # numbers already announced are never given out again
        if last:
            self.db.execute("DELETE FROM sqlite_sequence WHERE name='inbox'")
            top = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM inbox").fetchone()[0]
            self.db.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('inbox', ?)", (max(last, top),))
        for p in sorted((self.home / "workspaces").glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                    self.db.execute("INSERT OR IGNORE INTO workspaces VALUES (?, ?, ?)", (p.stem, e["seq"], _dump(e)))
                except (ValueError, KeyError):
                    continue

    # --- peers -------------------------------------------------------------------------------
    def _put_peer(self, p: dict) -> None:
        self.db.execute("INSERT INTO peers (id, data) VALUES (?, ?) ON CONFLICT (id) DO UPDATE SET data = excluded.data",
                        (p["id"], _dump(p)))

    def peers(self) -> dict[str, dict]:
        return {i: {**json.loads(d), "last_seen": s} for i, d, s in
                self.db.execute("SELECT id, data, last_seen FROM peers ORDER BY rowid")}

    def peer(self, endpoint_id: str) -> dict | None:
        row = self.db.execute("SELECT data FROM peers WHERE id = ?", (endpoint_id,)).fetchone()
        p = json.loads(row[0]) if row else None
        return None if (p is None or p.get("revoked")) else p

    def peer_by_name(self, name: str) -> dict | None:
        hits = [p for p in self.peers().values() if p["name"] == name and not p.get("revoked")]
        return hits[0] if len(hits) == 1 else None

    def touch(self, endpoint_id: str) -> None:
        self.db.execute("UPDATE peers SET last_seen = ? WHERE id = ?", (time.time(), endpoint_id))

    def add_peer(self, endpoint_id: str, name: str, ticket: str, role: str, scopes: list[str]) -> dict:
        bad = set(scopes) - set(SCOPES)
        if bad:
            raise ValueError(f"unknown scopes {bad}")
        # Two peers with one name would both be unreachable by name, and one could pose as the other.
        taken = {p["name"] for i, p in self.peers().items() if i != endpoint_id and not p.get("revoked")}
        base = name = clean_name(name)
        n = 2
        while name in taken:
            name, n = f"{base}-{n}", n + 1
        peer = {"id": endpoint_id, "name": name, "ticket": ticket, "role": role, "scopes": sorted(scopes),
                "revoked": False, "added": time.time()}
        self._put_peer(peer)
        return peer

    def revoke(self, name_or_id: str) -> str | None:
        """Cut a peer off. Returns their id, or None if there is no such active peer."""
        for p in self.peers().values():
            if name_or_id in (p["id"], p["name"]) and not p.get("revoked"):
                p.pop("last_seen")
                with self.tx():
                    self._put_peer({**p, "revoked": True})
                    self.db.execute("DELETE FROM outbox WHERE peer = ?", (p["id"],))
                    self.db.execute("DELETE FROM approvals WHERE peer = ?", (p["id"],))
                return p["id"]
        return None

    # --- invites (single use) ------------------------------------------------------------------
    def use_nonce(self, nonce: str) -> bool:
        return self.db.execute("INSERT OR IGNORE INTO nonces VALUES (?, ?)", (nonce, time.time())).rowcount == 1

    # --- outbox: messages for peers that are offline --------------------------------------------
    def outbox(self, peer_id: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT peer, params, ts FROM outbox WHERE ?1 IS NULL OR peer = ?1 ORDER BY n", (peer_id,))
        return [{"peer": p, "params": json.loads(m), "ts": ts} for p, m, ts in rows]

    def _outbox_put(self, peer_id: str, params: dict, ts: float) -> None:
        self.db.execute("INSERT OR IGNORE INTO outbox (mid, peer, params, ts) VALUES (?, ?, ?, ?)",
                        (params["message"]["messageId"], peer_id, _dump(params), ts))

    def outbox_add(self, peer_id: str, params: dict) -> None:
        n = self.db.execute("SELECT COUNT(*) FROM outbox WHERE peer = ?", (peer_id,)).fetchone()[0]
        if n >= OUTBOX_MAX:
            raise ValueError(f"{OUTBOX_MAX} messages already wait for this peer")
        self._outbox_put(peer_id, params, time.time())

    def outbox_drop(self, message_id: str) -> None:
        self.db.execute("DELETE FROM outbox WHERE mid = ?", (message_id,))

    def first_time(self, peer_id: str, message_id: str) -> bool:
        cur = self.db.execute("INSERT OR IGNORE INTO seen (key) VALUES (?)", (f"{peer_id}:{message_id}",))
        if cur.rowcount != 1:
            return False
        if cur.lastrowid % 500 == 0:
            self.db.execute("DELETE FROM seen WHERE n <= ?", (cur.lastrowid - SEEN_MAX,))
        return True

    # --- inbox and approvals -------------------------------------------------------------------
    def inbox_add(self, entry: dict) -> dict:
        entry = {"ts": time.time(), **entry}
        seq = self.db.execute("INSERT INTO inbox (data) VALUES (?)", (_dump(entry),)).lastrowid
        if seq % 500 == 0:
            self.db.execute("DELETE FROM inbox WHERE seq <= ?", (seq - INBOX_MAX,))
        return {"seq": seq, **entry}

    def inbox(self, after: int = 0, limit: int = PAGE) -> list[dict]:
        """Entries after `after`, oldest first. Without `after`: the newest ones."""
        order = "ASC" if after > 0 else "DESC"
        rows = self.db.execute(f"SELECT seq, data FROM inbox WHERE seq > ? ORDER BY seq {order} LIMIT ?",
                               (after, max(1, min(limit, PAGE)))).fetchall()
        return [{"seq": s, **json.loads(d)} for s, d in (rows if after > 0 else reversed(rows))]

    def last_seq(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM inbox").fetchone()[0]

    def approvals(self) -> dict[str, dict]:
        return {i: json.loads(d) for i, d in self.db.execute("SELECT id, data FROM approvals ORDER BY rowid")}

    def set_approval(self, key: str, entry: dict | None) -> None:
        if entry is None:
            self.db.execute("DELETE FROM approvals WHERE id = ?", (key,))
        else:
            self.db.execute("INSERT OR REPLACE INTO approvals VALUES (?, ?, ?)", (key, entry.get("from"), _dump(entry)))

    def approvals_from(self, peer_id: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM approvals WHERE peer = ?", (peer_id,)).fetchone()[0]

    # --- workspaces: append-only logs hosted by their creator ----------------------------------
    @staticmethod
    def check_ws(ws: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(ws)):
            raise ValueError("workspace names are letters, digits, - and _ (at most 64)")
        return ws

    def ws_append(self, ws: str, author: str, author_name: str, trusted: bool, kind: str, body) -> dict:
        self.check_ws(ws)
        with self.tx():
            n = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM workspaces WHERE ws = ?", (ws,)).fetchone()[0]
            if n >= WS_MAX:
                raise ValueError("this workspace is full: start a new one")
            entry = {"ws": ws, "seq": n + 1, "ts": time.time(), "author": author, "author_name": author_name,
                     "trusted": trusted, "kind": kind, "body": body}
            self.db.execute("INSERT INTO workspaces VALUES (?, ?, ?)", (ws, n + 1, _dump(entry)))
        return entry

    def ws_read(self, ws: str, after: int = 0, limit: int = PAGE) -> list[dict]:
        rows = self.db.execute("SELECT data FROM workspaces WHERE ws = ? AND seq > ? ORDER BY seq LIMIT ?",
                               (self.check_ws(ws), after, max(1, min(limit, PAGE))))
        return [json.loads(d) for (d,) in rows]


class _Tx:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def __enter__(self):
        self.outer = not self.db.in_transaction
        if self.outer:
            self.db.execute("BEGIN IMMEDIATE")

    def __exit__(self, exc, *_):
        if self.outer:
            self.db.execute("ROLLBACK" if exc else "COMMIT")
