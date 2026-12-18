#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

# The nightly eval run (cluster-build#2, step 5): launchd starts it at 02:00
# (ops/com.lantz.evals-nightly.plist; install with ops/install-nightly.sh). It runs every task
# against each role's current model from a clean copy of ai/evals at origin/master
# (~/ai-env/evals/src, never this checkout, so uncommitted work never runs at night), then the
# report at the router's /evals/ is rebuilt. One run at a time; each night's output is
# ~/ai-env/evals/logs/<run date>.log.
#   ops/nightly.sh                              # what launchd runs: every task
#   ops/nightly.sh --role coder --model X       # by hand: a candidate model (run.py's options)
set -uo pipefail
HOME_DIR=$HOME/ai-env/evals
SRC=$HOME_DIR/src
LOGS=$HOME_DIR/logs
SERVER=${EVALS_GIT:-ssh://git@synology.blantz.net:2222/ai/evals.git}
mkdir -p "$LOGS"
log=$LOGS/$(date +%Y%m%d-%H%M%S).log
exec >>"$log" 2>&1

# launchd's environment has no SDKMAN JDK or Homebrew Python; the grades need Java 27 and Gradle
# without a daemon (one started here must not serve the user's own builds).
export JAVA_HOME=$HOME/.sdkman/candidates/java/current
export PATH=$JAVA_HOME/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
export GRADLE_OPTS="-Dorg.gradle.daemon=false ${GRADLE_OPTS:-}"
export GIT_TERMINAL_PROMPT=0

lock=$HOME_DIR/nightly.lock
if ! mkdir "$lock" 2>/dev/null; then
  echo "$(date '+%F %T') another run holds $lock; not starting"
  exit 0
fi
trap 'rm -rf "${lock:?}"' EXIT

echo "$(date '+%F %T') nightly evals start"
if [[ -d $SRC/.git ]]; then
  git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q --force --detach origin/master
else
  git clone -q "$SERVER" "$SRC"
fi || { echo "can't update $SRC"; exit 1; }
echo "evals at $(git -C "$SRC" log -1 --format='%h %s' | cut -c1-80)"
cd "$SRC" && python3 run.py "$@"
rc=$?
echo "$(date '+%F %T') nightly evals end (exit $rc)"
find "$LOGS" -name '*.log' -mtime +60 -delete
exit $rc
