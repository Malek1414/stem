# Security

Please report problems privately through [a security advisory](https://github.com/Malek1414/stem/security/advisories/new),
not in a public issue.

## What stem protects

- **Who may talk to you.** Every computer has an Ed25519 key that never leaves it (`~/.stem/link/secret.key`).
  Only computers that redeemed one of your single-use invites get through. A stranger can send one small request,
  which has to be a valid invite.
- **What others can read.** Connections are encrypted end to end (QUIC, TLS 1.3). A relay sees encrypted bytes,
  the two ids, the IP addresses and the timing.
- **What others can make your Claude do.** Text from other people is marked `trusted: false`, and the tools tell
  Claude to treat it as data. Their task cards wait until you approve them. The notice that wakes a session
  contains names and counts, never message text.
- **Floods.** Message size, request rate, open requests, queues and wake-ups (12 an hour) are limited.

## What it does not protect

- Marking text as untrusted lowers the risk of prompt injection, it does not remove it. Connect people you trust,
  and keep Claude Code's permission prompts on.
- Whoever redeems an invite first becomes the peer. Send invites privately and cancel the ones you do not need.
- Messages lie unencrypted in `~/.stem/link` (readable by your user only).
- A `role=self` peer is trusted fully: its tasks run without approval. Use it for your own computers only.
