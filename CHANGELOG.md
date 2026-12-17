# Changelog

## 0.3.0

- An idle Claude Code session is woken when something arrives. Turn it off with "stop waking me for stem messages".
- Messages are stored in SQLite, together with their id: a crash or `kill -9` neither loses nor doubles one.
  Existing data is taken over on the first start; the old JSON files stay where they are.
- The plugin starts, updates and replaces the background daemon itself. Only one can run per computer.
- `link_doctor` checks the whole link and says what is wrong.
- Limits for message size, request rate, open requests and queues, for peers and for strangers.
- Several relays of your own instead of the public ones.
- Tests on macOS and Linux, and a benchmark against other tools (`bench/compare.py`).
- The agent training code and the KV-cache exchange are gone from this repository. They are still in tag `v0.2.0`.
  stem needs no GPU computer.
- Peers with 0.1 and 0.2 stay connected.

## 0.2.0

- Messages to someone offline wait and are delivered later, notices at session start and with the next prompt,
  cancelling invites, revoking peers.
