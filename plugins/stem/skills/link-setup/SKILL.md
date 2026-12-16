---
name: link-setup
description: Set up or repair the stem link daemon on this machine - make it start at login, choose the node name and port, check it is reachable. Triggers on "set up the link", "install the link daemon", "link not running", "make the link permanent".
---

# Set up the link daemon

1. Needs `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and, git.
2. Ask the user for a node name (default: their username) and confirm the port (default 47100).
3. Run `bash "${CLAUDE_PLUGIN_ROOT}/scripts/install-daemon.sh" <name> <port>`.
   macOS: a LaunchAgent `com.stem.link`. Linux: a systemd user unit; tell the user to run
   `sudo loginctl enable-linger $USER` so it survives logout (they must run sudo themselves).
4. Check with `link_status()`; it should show the name and `mode: relay`.
5. After a plugin update, run step 3 again so the daemon runs the new version too.
6. To connect, see the `link` skill (invite / join).

Developers with a checkout can set `STEM_SRC=/path/to/stem` (with a `.venv`) before installing,
so the daemon runs their local code instead of the GitHub version.
