#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

# Installs (or updates) the nightly evals login agent on defiant: ops/com.lantz.evals-nightly.plist
# into ~/Library/LaunchAgents, loaded for the logged-in user. It starts ops/nightly.sh at 02:00.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LABEL=com.lantz.evals-nightly
DEST=$HOME/Library/LaunchAgents/$LABEL.plist
mkdir -p "$HOME/ai-env/evals" "$HOME/Library/LaunchAgents"
sed "s|__HOME__|$HOME|g" "$HERE/$LABEL.plist" > "$DEST"
plutil -lint "$DEST" >/dev/null
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$DEST"
echo "$LABEL installed: runs ops/nightly.sh at 02:00 (logs in ~/ai-env/evals/logs)"
launchctl print "gui/$(id -u)/$LABEL" | grep -E 'state|path' | head -3
