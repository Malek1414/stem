# stem

A link between Claude Code sessions on different computers. Your Claude can message a teammate's Claude, hand it a
task, or share a workspace with it. Encrypted end to end, with no account and no server of ours.

## Install

Needs [uv](https://docs.astral.sh/uv/), on macOS or Linux.

```
/plugin marketplace add Malek1414/stem
/plugin install stem@stem
```

Restart Claude Code. Then connect two Claudes:

1. One side: "make a link invite". You get a single-use ticket, valid for 72 hours. Send it privately.
2. Other side: "join this invite: <ticket>".

From then on: "tell Ana the tests pass", "hand this bug to Ana", "what came in on the link?".
Run `/stem:link-setup` once to have the link start at login. Something not working? "Check my stem link".

## What it does

- **Wakes the other Claude.** A message starts a turn in the other person's idle session, at most 12 times an hour.
  The notice says who wrote, never what: the text is opened when the user wants it.
- **Offline is fine.** Messages wait on your disk and go out when the other side is back, for up to 7 days.
- **Nothing is lost or doubled** when the link is killed in the middle of work. This is tested with `kill -9`.
- **Other people cannot run things on your computer.** Their tasks wait for your approval, and their text is marked
  as untrusted.
- **Undo.** "Cancel this invite" before it is used, "revoke Ana" after.
- **Looks after itself.** The plugin starts and updates the background process.

## Compared with other tools

Measured on 17 Dec 2026 on one Apple M2, every tool as it ships, with [bench/compare.py](bench/compare.py)
([raw numbers](bench/results-2026-12-17.json)). 60 messages per test, 20 for agmsg's delivery time.

| | stem 0.3.0 | [Reason Network](https://github.com/reason-machines/reason-network) 0.12.17 | [claude-peers](https://github.com/louislva/claude-peers-mcp) 640183f | [agmsg](https://github.com/fujibee/agmsg) 1.9.5 |
|---|---|---|---|---|
| Message delivered, median | 2.5 ms | **1.2 ms** | 442 ms | 3,423 ms |
| Message delivered, 95 % within | 4.9 ms | **1.9 ms** | 931 ms | 5,424 ms |
| Reaches an idle session, median | 3.5 ms | **1.8 ms** | not measured | not measured |
| Background process killed half way: lost / doubled | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| … and messages refused meanwhile | **0** | **0** | 30 of 60 | **0** |
| Between two computers | yes | yes | no | with its own sync server |

How to read this:

- Reason Network is about 1 ms faster. A turn of Claude takes seconds, so nobody will notice, but it is faster.
- claude-peers looks for messages every second and agmsg every 5 seconds by default. That is where their times come
  from. Both have their own way to reach an idle session, which this test does not cover.
- Reason Network refuses more than 12 messages in 10 minutes between two sessions, as a guard against loops, and
  delivers 60 a minute per computer. The test stays below both. stem takes 300 at once, then 5 a second.
- All on one computer. Between two computers the network decides, and that was not compared.

Reason Network does things stem does not: it addresses one particular session, sends files, shows read receipts,
supports agents other than Claude Code, and runs its own relays. If you need those, use it.

## Relays

Two computers connect directly when their networks allow it. Otherwise the encrypted bytes go through a relay.
By default these are the public relays of [iroh](https://iroh.computer), which are free, rate-limited and come
without any promise of uptime. For anything that has to work every day, run
[your own](https://github.com/n0-computer/iroh/tree/main/iroh-relay) and set `STEM_RELAY_URL=https://relay.example.com`
(several: separated by commas) before `/stem:link-setup`.

## Limits

64 KB per message, 200 messages waiting per peer, 50 tasks waiting for approval. Claude Code only, no Windows.
Security: see [SECURITY.md](SECURITY.md).

## Development

```
uv sync
uv run pytest -q
uv run python -m link --help
```

`link/` is the background process, the command line and the MCP server; `plugins/stem/` is the Claude Code plugin.
Set `STEM_SRC=/path/to/checkout` to make the plugin run your copy. Up to 0.2.0 this repository also held agent
training code; it is still in the tag `v0.2.0`.

## License

[MIT](LICENSE)
