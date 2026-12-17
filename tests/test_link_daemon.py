import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from link.daemon import Daemon, call, control_path

ROOT = Path(__file__).parents[1]


@pytest.fixture
async def two_daemons():
    homes = [Path(tempfile.mkdtemp(prefix="afl-", dir="/tmp")) for _ in range(2)]  # short: unix socket path limit
    ds = [Daemon(h, bind="127.0.0.1:0", name=n) for h, n in zip(homes, ("malek", "friend"))]
    tasks = [asyncio.create_task(d.serve()) for d in ds]
    for h in homes:
        for _ in range(100):
            if control_path(h).exists():
                break
            await asyncio.sleep(0.05)
    yield homes
    for t in tasks:
        t.cancel()
    for d in ds:
        await d.node.close()
    for h in homes:
        shutil.rmtree(h, ignore_errors=True)


async def test_daemon_end_to_end(two_daemons):
    me, friend = two_daemons
    assert (await call({"cmd": "status"}, me))["name"] == "malek"
    invite = (await call({"cmd": "invite", "role": "peer"}, me))["invite"]
    assert (await call({"cmd": "join", "invite": invite}, friend))["name"] == "malek"

    waiter = asyncio.create_task(call({"cmd": "wait", "after": 1, "timeout": 10}, me))  # seq 1 = peer_joined
    await asyncio.sleep(0.2)
    await call({"cmd": "send", "peer": "malek", "text": "hello"}, friend)
    got = await waiter
    assert got[0]["type"] == "text" and got[0]["text"] == "hello" and got[0]["trusted"] is False

    card = {"goal": "review my PR", "done_criteria": {"description": "comments posted"}}
    res = await call({"cmd": "card", "peer": "malek", "card": card}, friend)
    assert res["status"] == "waiting_for_approval"
    assert res["card_id"] in await call({"cmd": "approvals"}, me)
    await call({"cmd": "approve", "card_id": res["card_id"]}, me)
    assert (await call({"cmd": "inbox"}, friend))[-1]["kind"] == "accepted"

    with pytest.raises(RuntimeError, match="unknown command"):
        await call({"cmd": "format_disk"}, me)


async def test_wait_times_out_empty(two_daemons):
    me, _ = two_daemons
    assert await call({"cmd": "wait", "after": 999, "timeout": 0.3}, me) == []


async def test_mcp_server_lists_link_tools():
    from link.mcp_server import make_server
    names = {t.name for t in await make_server().list_tools()}
    assert {"link_send", "link_send_card", "link_wait", "link_approve", "link_workspace_read"} <= names


async def test_second_daemon_for_the_same_home_is_refused(two_daemons):
    from link.daemon import AlreadyRunning
    with pytest.raises(AlreadyRunning):
        Daemon(two_daemons[0])


def cli(home, *args):
    env = {**os.environ, "STEM_LINK_HOME": str(home), "PYTHONPATH": str(ROOT), "STEM_LINK_NAME": "t"}
    env.pop("STEM_SRC", None)
    return subprocess.run([sys.executable, "-m", "link", *args], env=env, capture_output=True, text=True, timeout=60)


@pytest.fixture
def home():
    h = Path(tempfile.mkdtemp(prefix="afl-", dir="/tmp"))
    (h / "settings.json").write_text(json.dumps({"name": "t", "mode": "p2p"}))
    yield h
    cli(h, "stop")
    shutil.rmtree(h, ignore_errors=True)


def test_ensure_starts_one_daemon_and_replaces_an_older_one(home):
    from link import __version__
    with ThreadPoolExecutor(4) as pool:  # several sessions open at the same moment
        got = [json.loads(r.stdout) for r in pool.map(lambda _: cli(home, "ensure"), range(4))]
    assert len({g["id"] for g in got}) == 1 and got[0]["version"] == __version__
    time.sleep(3)  # the ones that lost the race give up
    assert cli(home, "stop").returncode == 0
    assert cli(home, "status").returncode == 1  # none of the others took its place
    old = subprocess.Popen([sys.executable, "-c", "import link; link.__version__ = '0.2.9'\n"
                            "from link.__main__ import main; main(['run', '--mode', 'p2p'])"],
                           env={**os.environ, "STEM_LINK_HOME": str(home), "PYTHONPATH": str(ROOT), "STEM_SRC": ""})
    try:
        for _ in range(100):
            if cli(home, "status").returncode == 0:
                break
        assert json.loads(cli(home, "status").stdout)["version"] == "0.2.9"
        new = json.loads(cli(home, "ensure").stdout)
        assert new["version"] == __version__ and new["id"] == got[0]["id"]
        assert old.wait(10) == 0
    finally:
        old.kill()


def test_nothing_delivered_is_lost_when_the_daemon_is_killed(home):
    """Kill -9 in the middle of writing: every entry that was confirmed is there afterwards."""
    from link.state import State
    code = ("import sys; from link.state import State; s = State(sys.argv[1])\n"
            "while True: print(s.inbox_add({'type': 'text', 'text': 'x' * 500})['seq'], flush=True)")
    p = subprocess.Popen([sys.executable, "-c", code, str(home)], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    confirmed = [int(p.stdout.readline()) for _ in range(300)]
    p.send_signal(signal.SIGKILL)
    p.wait()
    st = State(home)
    assert st.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert {s for (s,) in st.db.execute("SELECT seq FROM inbox")} >= set(confirmed)


def test_doctor_says_what_to_do(home):
    r = cli(home, "doctor")
    assert r.returncode == 1 and "not running" in r.stdout
    cli(home, "ensure")
    assert "daemon running as t" in cli(home, "doctor").stdout
