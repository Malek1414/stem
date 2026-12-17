"""stem <command>

run [--name N] [--bind ADDR] [--mode p2p|relay] [--relay-url URL]   start the daemon
mcp                                                                 MCP server for Claude Code (stdio)
ensure | stop | doctor [--json] | version                           start or update, stop, check the daemon
wake on|off                                                         wake an idle session for new messages
status | peers | approvals | inbox [--after N]
invite [--role peer|self] [--ttl-hours H]                           single-use invite
join <invite> [--own-machine] | cancel-invite <invite> | revoke <peer> | approve <card_id> | deny <card_id> [--reason R]
send <peer> <text>                                                  free-text A2A message
Environment: STEM_LINK_HOME (default ~/.stem/link)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .state import DEFAULT_HOME


def main(argv=None) -> int:
    home = Path(os.environ.get("STEM_LINK_HOME", DEFAULT_HOME))
    ap = argparse.ArgumentParser(prog="stem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name")
    r.add_argument("--bind", default="0.0.0.0:0")
    r.add_argument("--mode", choices=["p2p", "relay"])
    r.add_argument("--relay-url", help="your own relay instead of the public ones; several separated by commas")
    sub.add_parser("mcp")
    sub.add_parser("doctor").add_argument("--json", action="store_true")
    sub.add_parser("wake").add_argument("arg", choices=["on", "off"])
    for c in ("status", "peers", "approvals", "ensure", "stop", "version"):
        sub.add_parser(c)
    i = sub.add_parser("inbox")
    i.add_argument("--after", type=int, default=0)
    iv = sub.add_parser("invite")
    iv.add_argument("--role", default="peer", choices=["peer", "self"])
    iv.add_argument("--ttl-hours", type=float, default=72)
    j = sub.add_parser("join")
    j.add_argument("arg")
    j.add_argument("--own-machine", action="store_true", help="the invite is from another machine of yours")
    for c in ("cancel-invite", "revoke", "approve"):
        sub.add_parser(c).add_argument("arg")
    d = sub.add_parser("deny")
    d.add_argument("arg")
    d.add_argument("--reason", default="")
    s = sub.add_parser("send")
    s.add_argument("peer")
    s.add_argument("text")
    a = ap.parse_args(argv)

    if a.cmd == "version":
        print(__version__)
        return 0
    if a.cmd == "run":
        logging.basicConfig(level=os.environ.get("STEM_LOG", "WARNING").upper(),
                            format="%(asctime)s %(levelname)s %(message)s")
        from .daemon import AlreadyRunning, Daemon

        async def run():
            for wait in range(50, -1, -1):  # one that is just stopping still holds the lock for a moment
                try:
                    d = Daemon(home, a.bind, a.name)
                    break
                except AlreadyRunning as e:
                    if not wait or not e.stopping:
                        raise
                    await asyncio.sleep(0.2)
            st = d.node.state
            st.settings.update({k: v for k, v in (("mode", a.mode), ("relay_url", a.relay_url)) if v})
            st.save_settings()
            await d.serve()
        try:
            asyncio.run(run())
        except AlreadyRunning as e:
            print(e, file=sys.stderr)
            return 3
        return 0
    if a.cmd in ("ensure", "doctor"):
        from . import manage
        if a.cmd == "ensure":
            print(json.dumps(asyncio.run(manage.ensure(home)), indent=1, ensure_ascii=False))
            return 0
        found = asyncio.run(manage.doctor(home))
        if a.json:
            print(json.dumps([{"ok": ok, "what": what} for ok, what in found], indent=1, ensure_ascii=False))
        else:
            for ok, what in found:
                print({True: "ok   ", False: "FIX  ", None: "note "}[ok] + what)
        return 1 if any(ok is False for ok, _ in found) else 0
    if a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
        return 0

    from .daemon import call
    req = {"status": {"cmd": "status"}, "peers": {"cmd": "peers"}, "approvals": {"cmd": "approvals"},
           "wake": {"cmd": "wake", "on": getattr(a, "arg", "") == "on"},
           "inbox": {"cmd": "inbox", "after": getattr(a, "after", 0)},
           "invite": {"cmd": "invite", "role": getattr(a, "role", "peer"), "ttl_hours": getattr(a, "ttl_hours", 72)},
           "join": {"cmd": "join", "invite": getattr(a, "arg", ""), "own_machine": getattr(a, "own_machine", False)},
           "cancel-invite": {"cmd": "cancel_invite", "invite": getattr(a, "arg", "")},
           "revoke": {"cmd": "revoke", "peer": getattr(a, "arg", "")},
           "approve": {"cmd": "approve", "card_id": getattr(a, "arg", "")},
           "deny": {"cmd": "deny", "card_id": getattr(a, "arg", ""), "reason": getattr(a, "reason", "")},
           "send": {"cmd": "send", "peer": getattr(a, "peer", ""), "text": getattr(a, "text", "")}}.get(a.cmd)
    try:
        if a.cmd == "stop":
            from . import manage
            return 0 if asyncio.run(manage.stop(home)) else 1
        print(json.dumps(asyncio.run(call(req, home)), indent=1, ensure_ascii=False))
    except (FileNotFoundError, ConnectionRefusedError):
        print("the link daemon is not running: start it with `stem ensure`", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
