---
name: link-setup
description: Set up or repair the stem link daemon on this machine - make it start at login, choose the node name and port, check it is reachable. Triggers on "set up the link", "install the link daemon", "link not running", "make the link permanent".
---

# Set up the link daemon

1. Needs `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and git.
2. Ask the user for a node name (default: their username) and confirm the port (default 47100).
3. Run `bash "${CLAUDE_PLUGIN_ROOT}/scripts/install-daemon.sh" <name> <port>`.
   macOS: a LaunchAgent `com.stem.link`. Linux: a systemd user unit; tell the user to run
   `sudo loginctl enable-linger $USER` so it survives logout (they must run sudo themselves).
4. Check with `link_doctor()`; every line should be ok.
5. Updates need nothing: the daemon is replaced when the updated plugin starts. Coming from 0.1 or 0.2, run
   step 3 once.
6. Own relay (optional): set `STEM_RELAY_URL` before step 3, or run `stem run --mode relay --relay-url <url>`.
7. To connect, see the `link` skill (invite / join).

Developers with a checkout can set `STEM_SRC=/path/to/stem` (with a `.venv`) before installing,
so the daemon runs their local code instead of the GitHub version.
