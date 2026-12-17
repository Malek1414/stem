"""One link node: an iroh endpoint that speaks A2A messages plus a few link operations.

Wire format: one request per QUIC bidirectional stream, JSON, then one JSON response. Operations:
  join       redeem a signed, single-use invite (adds the caller's authenticated endpoint id as a peer)
  a2a        an A2A SendMessage request (protobuf JSON mapping): text, task card or progress event
  ws_append  append to a workspace this node hosts (append-only; authors recorded)
  ws_read    read a workspace this node hosts
Every operation except join requires a known, unrevoked peer with the matching scope. Task cards from
anyone but the owner's own nodes (role "self") wait for the owner's approval before they count as accepted.
Workspace entries from others are marked untrusted (memory tampering risk: arXiv 2512.15790).

Limits: a stranger gets one small request (an invite) and nothing else. A peer gets bounded sizes, a bounded
rate and a bounded number of requests at once; "busy" tells the sender to keep the message and try later."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid

import iroh
from a2a import types as t
from google.protobuf import json_format

from . import cards
from .state import APPROVALS_MAX, SCOPES, State

ALPN = b"agent-forge/link/1"
MAX_FRAME = 8 << 20  # an answer we asked for
MAX_REQUEST = 1 << 20  # a request from a peer
MAX_STRANGER = 16 << 10  # a request from someone we do not know: only an invite fits
MAX_TEXT = 64 << 10  # bytes of one message, card or workspace entry
READ_TIMEOUT = 30  # seconds for a request to arrive
STREAMS = 16  # requests handled at once per connection
STRANGERS = 32  # connections from unknown endpoints at once
RATE, BURST = 5.0, 300  # requests per second and burst, per peer (own machines: ten times that)
SEND_TIMEOUT = 20  # seconds until a peer counts as offline and the message waits in the outbox
RETRY_EVERY = 30
OUTBOX_DAYS = 7

log = logging.getLogger("stem")


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class LinkError(Exception):
    """The other side (or this one) refuses: trying again does not help."""


class Busy(Exception):
    """The other side asks to try again later."""


def _check_size(what: str, obj) -> None:
    n = len(obj.encode() if isinstance(obj, str) else _canon(obj))
    if n > MAX_TEXT:
        raise LinkError(f"{what} is too large ({n // 1024} KB, at most {MAX_TEXT // 1024} KB): send a link or a path")


class Node:
    def __init__(self, state: State, bind: str = "0.0.0.0:0", on_event=None):
        self.state = state
        self.bind = bind
        self.on_event = on_event or (lambda entry: None)
        self.ep: iroh.Endpoint | None = None
        self._conns: dict[str, iroh.Connection] = {}
        self._accept_task: asyncio.Task | None = None
        self._retry_task: asyncio.Task | None = None
        self._sending: dict[str, asyncio.Lock] = {}
        self._dialing: dict[str, asyncio.Lock] = {}
        self._buckets: dict[str, tuple[float, float]] = {}
        self._strangers = 0
        self._tasks: set[asyncio.Task] = set()  # asyncio only keeps weak references
        self.online = False

    # --- lifecycle ---------------------------------------------------------------------------
    async def start(self) -> None:
        b = iroh.EndpointBuilder()
        b.secret_key(self.state.secret.to_bytes())
        mode = self.state.settings.get("mode", "p2p")
        relays = [u.strip() for u in (self.state.settings.get("relay_url") or "").split(",") if u.strip()]
        if mode == "relay":
            b.apply_n0()  # discovery + relays; relays only ever see end-to-end encrypted QUIC
            if relays:
                b.relay_mode(iroh.RelayMode.custom_from_urls(relays))
        else:
            b.apply_minimal()  # peer-to-peer only: no discovery service, no relay
            b.relay_mode(iroh.RelayMode.disabled())
        b.alpns([ALPN])
        b.bind_addr(self.bind)
        self.ep = await b.bind()
        if mode == "relay":
            self._spawn(self._wait_online())
        self._accept_task = asyncio.create_task(self._accept_loop())
        self._retry_task = asyncio.create_task(self._retry_loop())

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _wait_online(self) -> None:
        await self.ep.online()
        self.online = True

    async def close(self) -> None:
        for task in (self._accept_task, self._retry_task, *self._tasks):
            if task:
                task.cancel()
        if self.ep:
            await self.ep.close()
        self.state.close()

    @property
    def id(self) -> str:
        return self.state.id

    def ticket(self) -> str:
        return str(iroh.EndpointTicket.from_addr(self.ep.addr()))

    # --- invites -----------------------------------------------------------------------------
    def make_invite(self, role: str = "peer", scopes: list[str] | None = None, ttl_hours: float = 72) -> str:
        if role not in ("self", "peer"):
            raise ValueError("role is self (your own machines) or peer (other people)")
        scopes = list(scopes or (SCOPES if role == "self" else ["message", "request", "workspace"]))
        payload = {"v": 1, "inviter": self.id, "inviter_name": self.state.settings["name"], "ticket": self.ticket(),
                   "role": role, "scopes": sorted(scopes), "expires": time.time() + ttl_hours * 3600,
                   "nonce": uuid.uuid4().hex}
        sig = self.state.secret.sign(_canon(payload)).to_bytes()
        return "afl1." + _b64(_canon({"p": payload, "s": _b64(sig)}))

    @staticmethod
    def read_invite(invite: str) -> tuple[dict, bytes]:
        if not invite.startswith("afl1."):
            raise LinkError("not a stem invite")
        outer = json.loads(_unb64(invite[5:]))
        return outer["p"], _unb64(outer["s"])

    def cancel_invite(self, invite: str) -> dict:
        """Make an invite issued by this node useless. Needs the code itself; works for any unused one."""
        payload = self._check_invite(invite)
        if not self.state.use_nonce(payload["nonce"]):
            raise LinkError("invite was already used or cancelled; revoke the peer to cut them off")
        return {"cancelled": True}

    async def revoke(self, name_or_id: str) -> bool:
        peer_id = self.state.revoke(name_or_id)
        conn = self._conns.pop(peer_id, None) if peer_id else None
        if conn:
            conn.close(0, b"revoked")
        return peer_id is not None

    async def join(self, invite: str, own_machine: bool = False) -> dict:
        """own_machine must be set for role=self invites: the inviter's cards then run here unapproved."""
        payload, _ = self.read_invite(invite)
        if payload["role"] == "self" and not own_machine:
            raise LinkError("this invite is for linking your own machines: whoever sent it could run tasks here "
                            "without approval. Join it only if you made it yourself (own_machine=true)")
        if payload["inviter"] == self.id:
            raise LinkError("this is your own invite: give it to the other side")
        try:
            res = await asyncio.wait_for(self._join_request(payload, {
                "op": "join", "invite": invite, "name": self.state.settings["name"], "ticket": self.ticket()}), 45)
        except asyncio.TimeoutError:
            raise LinkError(f"{payload['inviter_name']} is not reachable: their computer has to be on and online "
                            "while you join. The invite is still valid")
        scopes = list(SCOPES)  # what we let the inviter do here; their cards still need approval unless role self
        return self.state.add_peer(payload["inviter"], res["name"], payload["ticket"], payload["role"], scopes)

    # --- outgoing ----------------------------------------------------------------------------
    async def _connect(self, peer_id: str, ticket: str) -> iroh.Connection:
        async with self._dialing.setdefault(peer_id, asyncio.Lock()):
            conn = self._conns.get(peer_id)
            if conn is None or conn.close_reason() is not None:
                addr = iroh.EndpointTicket.from_string(ticket).endpoint_addr()
                conn = self._conns[peer_id] = await self.ep.connect(addr, ALPN)
            return conn

    async def _roundtrip(self, conn: iroh.Connection, req: dict) -> dict:
        bi = await conn.open_bi()
        s = bi.send()
        await s.write_all(json.dumps(req).encode())
        await s.finish()
        res = json.loads(await bi.recv().read_to_end(MAX_FRAME))
        if res.get("busy"):
            raise Busy(res.get("error", "busy"))
        if not res.get("ok"):
            raise LinkError(res.get("error", "request failed"))
        return res.get("result", {})

    async def _join_request(self, payload: dict, req: dict) -> dict:
        addr = iroh.EndpointTicket.from_string(payload["ticket"]).endpoint_addr()
        conn = await self.ep.connect(addr, ALPN)
        try:
            if str(conn.remote_id()) != payload["inviter"]:
                raise LinkError("the invite leads to someone other than its author")
            return await self._roundtrip(conn, req)
        finally:
            conn.close(0, b"done")

    async def _request(self, peer_name: str, req: dict) -> dict:
        peer = self.state.peer_by_name(peer_name) or self.state.peer(peer_name)
        if not peer:
            raise LinkError(f"no active peer called {peer_name}")
        for attempt in (1, 2):
            try:
                res = await self._roundtrip(await self._connect(peer["id"], peer["ticket"]), req)
                self.state.touch(peer["id"])
                return res
            except (LinkError, Busy):
                raise
            except Exception:
                self._conns.pop(peer["id"], None)  # stale connection: reconnect once
                if attempt == 2:
                    raise

    async def ping(self, peer_name: str, n: int = 10) -> dict:
        """Round trips over the open connection, with no disk writes on either side."""
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            await self._request(peer_name, {"op": "ping"})
            ts.append((time.perf_counter() - t0) * 1000)
        ts.sort()
        return {"n": n, "median_ms": round(ts[n // 2], 2), "p95_ms": round(ts[min(n - 1, int(0.95 * n))], 2),
                "min_ms": round(ts[0], 2), "paths": self.paths(peer_name)}

    def paths(self, peer_name: str) -> list[dict]:
        """Network paths of the open connection to a peer: direct UDP or relay, and their RTT."""
        peer = self.state.peer_by_name(peer_name) or self.state.peer(peer_name)
        conn = self._conns.get(peer["id"]) if peer else None
        if conn is None:
            return []
        return [{"kind": "relay" if p.is_relay else "direct", "remote": str(p.remote_addr), "selected": p.is_selected,
                 "rtt_ms": p.rtt_ms} for p in conn.paths()]

    async def _send_a2a(self, peer_name: str, msg: t.Message) -> dict:
        """Deliver now, or keep the message on disk and deliver it when the peer is back, in order."""
        params = json_format.MessageToDict(t.SendMessageRequest(message=msg))
        peer = self.state.peer_by_name(peer_name) or self.state.peer(peer_name)
        if not peer:
            raise LinkError(f"no active peer called {peer_name}")
        if await self.flush(peer["id"]):
            async with self._lock(peer["id"]):
                try:
                    return await self._deliver(peer["id"], params)
                except LinkError:
                    raise
                except Exception as e:
                    log.info("not delivered to %s yet: %r", peer["name"], e)
        self.state.outbox_add(peer["id"], params)
        return {"status": "queued", "note": f"{peer['name']} cannot take it right now (offline or busy); "
                                            "it is delivered on its own as soon as they can"}

    def _lock(self, peer_id: str) -> asyncio.Lock:
        return self._sending.setdefault(peer_id, asyncio.Lock())

    async def _deliver(self, peer_id: str, params: dict) -> dict:
        try:
            return await asyncio.wait_for(
                self._request(peer_id, {"op": "a2a", "method": "SendMessage", "params": params}), SEND_TIMEOUT)
        except asyncio.TimeoutError:
            self._conns.pop(peer_id, None)
            raise

    async def flush(self, peer_id: str) -> bool:
        """Send what waits for a peer. False if they are still offline."""
        async with self._lock(peer_id):
            for m in self.state.outbox(peer_id):
                mid, why = m["params"]["message"]["messageId"], None
                if time.time() - m["ts"] > OUTBOX_DAYS * 86400:
                    why = f"not reachable for {OUTBOX_DAYS} days"
                else:
                    try:
                        await self._deliver(peer_id, m["params"])
                    except LinkError as e:  # they answered and refused, or we revoked them
                        why = str(e)
                    except Exception:
                        return False
                self.state.outbox_drop(mid)
                if why:
                    peer = self.state.peers().get(peer_id, {})
                    self._event({"type": "undelivered", "message_id": mid, "reason": why, "from": self.id,
                                 "from_name": self.state.settings["name"], "to_name": peer.get("name"),
                                 "trusted": True})
        return True

    async def _retry_loop(self) -> None:
        while True:
            await asyncio.sleep(RETRY_EVERY)
            for peer_id in {m["peer"] for m in self.state.outbox()}:
                try:
                    await self.flush(peer_id)
                except Exception:
                    log.exception("retry failed")  # one broken peer must not stop the others

    async def send_text(self, peer: str, text: str, context_id: str = "") -> dict:
        _check_size("the message", text)
        return await self._send_a2a(peer, cards.text_message(text, context_id))

    async def send_card(self, peer: str, card: cards.TaskCard) -> dict:
        msg = cards.card_message(card)
        _check_size("the card", json_format.MessageToDict(msg))
        return await self._send_a2a(peer, msg)

    async def send_progress(self, peer: str, card_id: str, kind: str, text: str = "", data: dict | None = None) -> dict:
        return await self._send_a2a(peer, cards.progress_message(card_id, kind, text, data))

    async def ws_append(self, ws: str, kind: str, body, host: str | None = None) -> dict:
        _check_size("the entry", body)
        if host is None:
            return self.state.ws_append(ws, self.id, self.state.settings["name"], True, kind, body)
        return await self._request(host, {"op": "ws_append", "ws": ws, "kind": kind, "body": body})

    async def ws_read(self, ws: str, after: int = 0, host: str | None = None) -> list[dict]:
        if host is None:
            return self.state.ws_read(ws, after)
        return (await self._request(host, {"op": "ws_read", "ws": ws, "after": after}))["entries"]

    # --- approvals ---------------------------------------------------------------------------
    async def approve(self, card_id: str) -> dict:
        a = self.state.approvals().get(card_id)
        if not a:
            raise LinkError(f"nothing waiting for approval with id {card_id}")
        with self.state.tx():
            self.state.set_approval(card_id, None)
            entry = self._event({"type": "card", "state": "accepted", "card": a["card"], "from": a["from"],
                                 "from_name": a["from_name"], "trusted": False, "approved": True})
        await self.send_progress(a["from"], card_id, "accepted", "approved by the owner")
        return entry

    async def deny(self, card_id: str, reason: str = "") -> None:
        a = self.state.approvals().get(card_id)
        if not a:
            raise LinkError(f"nothing waiting for approval with id {card_id}")
        self.state.set_approval(card_id, None)
        await self.send_progress(a["from"], card_id, "rejected", reason or "declined by the owner")

    # --- incoming ----------------------------------------------------------------------------
    def _event(self, entry: dict) -> dict:
        e = self.state.inbox_add(entry)
        self.on_event(e)
        return e

    async def _accept_loop(self) -> None:
        while True:
            inc = await self.ep.accept_next()
            if inc is None:
                return
            self._spawn(self._serve(inc))

    async def _serve(self, inc) -> None:
        try:
            conn = await asyncio.wait_for(self._accept(inc), READ_TIMEOUT)
        except Exception as e:
            log.info("connection not completed: %r", e)
            return
        remote = str(conn.remote_id())
        if self.state.peer(remote) is None:
            await self._serve_stranger(remote, conn)
            return
        slots = asyncio.Semaphore(STREAMS)
        while True:
            await slots.acquire()
            try:
                bi = await conn.accept_bi()
            except Exception:
                return
            self._spawn(self._stream(remote, bi, slots))

    @staticmethod
    async def _accept(inc) -> iroh.Connection:
        return await (await inc.accept()).connect()

    async def _serve_stranger(self, remote: str, conn: iroh.Connection) -> None:
        """Someone we do not know: one request, which has to be a valid invite, then the line is closed."""
        if self._strangers >= STRANGERS:
            conn.close(1, b"busy")
            return
        self._strangers += 1
        try:
            bi = await asyncio.wait_for(conn.accept_bi(), READ_TIMEOUT)
            await self._stream(remote, bi, None)
            await asyncio.wait_for(conn.closed(), 3)  # lets the answer reach them
        except Exception as e:
            log.info("stranger %s: %r", remote[:10], e)
        finally:
            self._strangers -= 1
            conn.close(0, b"done")

    def _rate_ok(self, peer: dict) -> bool:
        k = 10 if peer["role"] == "self" else 1
        now = time.monotonic()
        tokens, last = self._buckets.get(peer["id"], (BURST * k, now))
        tokens = min(BURST * k, tokens + (now - last) * RATE * k)
        self._buckets[peer["id"]] = (max(tokens - 1, 0) if tokens >= 1 else tokens, now)
        return tokens >= 1

    async def _stream(self, remote: str, bi, slots: asyncio.Semaphore | None) -> None:
        try:
            limit = MAX_REQUEST if self.state.peer(remote) else MAX_STRANGER
            req = json.loads(await asyncio.wait_for(bi.recv().read_to_end(limit), READ_TIMEOUT))
            res = {"ok": True, "result": await self._handle(remote, req)}
        except Busy as e:
            res = {"ok": False, "busy": True, "error": str(e)}
        except (LinkError, ValueError, KeyError, TypeError) as e:
            res = {"ok": False, "error": str(e) or e.__class__.__name__}
        except Exception as e:
            log.exception("request from %s failed", remote[:10])
            res = {"ok": False, "error": e.__class__.__name__}
        try:
            s = bi.send()
            await s.write_all(json.dumps(res).encode())
            await s.finish()
        except Exception as e:
            log.info("answer to %s lost: %r", remote[:10], e)  # they send again, with the same message id
        finally:
            if slots:
                slots.release()

    async def _handle(self, remote: str, req: dict) -> dict:
        op = req.get("op")
        if op == "join":
            return self._handle_join(remote, req)
        peer = self.state.peer(remote)
        if not peer:
            raise LinkError("unknown or revoked peer")
        if not self._rate_ok(peer):
            raise Busy("too many requests, try again later")
        self.state.touch(peer["id"])
        if op == "ping":
            return {"pong": True}
        need = {"a2a": "message", "ws_append": "workspace", "ws_read": "workspace"}.get(op)
        if need is None:
            raise LinkError(f"unknown op {op}")
        if need not in peer["scopes"]:
            raise LinkError(f"peer lacks the {need} scope")
        trusted = peer["role"] == "self"
        if op == "a2a":
            if req.get("method") != "SendMessage":
                raise LinkError("only SendMessage is supported over the link")
            _check_size("the message", req["params"])
            msg = json_format.ParseDict(req["params"], t.SendMessageRequest()).message
            d = cards.decode(msg)
            # Anything from a peer proves they are online: deliver what waits for them.
            if self.state.outbox(peer["id"]) and not self._lock(peer["id"]).locked():
                self._spawn(self.flush(peer["id"]))
            with self.state.tx():  # remembering the id and storing the message happen together
                return self._receive(peer, trusted, msg.message_id, d)
        if op == "ws_append":
            _check_size("the entry", req.get("body"))
            return self.state.ws_append(req["ws"], peer["id"], peer["name"], trusted, str(req.get("kind", "note"))[:40],
                                        req.get("body"))
        return {"entries": self.state.ws_read(req["ws"], int(req.get("after", 0)))}

    def _receive(self, peer: dict, trusted: bool, message_id: str, d: dict) -> dict:
        who = {"from": peer["id"], "from_name": peer["name"], "trusted": trusted}
        if d["type"] != "card":
            if self.state.first_time(peer["id"], message_id):
                self._event({**d, **who})
            return {"status": "delivered"}
        cid = d["card"]["id"]
        if "request" not in peer["scopes"]:
            raise LinkError("peer lacks the request scope")
        if not self.state.first_time(peer["id"], message_id):
            return {"status": "duplicate", "card_id": cid}
        if trusted:
            self._event({"type": "card", "state": "accepted", "card": d["card"], **who})
            return {"status": "accepted", "card_id": cid}
        if cid in self.state.approvals():
            # Otherwise a card could be swapped between reading it and approving it.
            raise LinkError("a card with this id already waits for approval")
        if self.state.approvals_from(peer["id"]) >= APPROVALS_MAX:
            raise LinkError(f"{APPROVALS_MAX} cards already wait for approval here")
        self.state.set_approval(cid, {"card": d["card"], **who, "ts": time.time()})
        self._event({"type": "approval_needed", "card": d["card"], **who})
        return {"status": "waiting_for_approval", "card_id": cid}

    def _check_invite(self, invite: str) -> dict:
        payload, sig = self.read_invite(invite)
        if payload["inviter"] != self.id:
            raise LinkError("invite was not issued by this node")
        try:
            self.state.secret.public().verify(_canon(payload), iroh.Signature.from_bytes(sig))
        except Exception:
            raise LinkError("invite signature is invalid")
        return payload

    def _handle_join(self, remote: str, req: dict) -> dict:
        payload = self._check_invite(req["invite"])
        if payload["expires"] < time.time():
            raise LinkError("invite expired")
        if str(iroh.EndpointTicket.from_string(str(req["ticket"])).endpoint_addr().id()) != remote:
            raise LinkError("the address does not belong to the one joining")
        with self.state.tx():
            if not self.state.use_nonce(payload["nonce"]):
                raise LinkError("invite already used or cancelled")
            peer = self.state.add_peer(remote, str(req.get("name") or "peer"), str(req["ticket"]), payload["role"],
                                       payload["scopes"])
            self._event({"type": "peer_joined", "from": remote, "from_name": peer["name"], "role": payload["role"],
                         "trusted": payload["role"] == "self"})
        return {"name": self.state.settings["name"]}
