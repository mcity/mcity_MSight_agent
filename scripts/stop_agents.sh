#!/usr/bin/env bash
# Kill switch: stop both agents' ability to act, then confirm it.
#   - the sentinel (watcher, investigator, fixer): SIGTERM, which it treats as a deliberate stop
#   - the MCP server on :8000, which every pipeline tool runs through (chat agent, REST API, sentinel)
# The pipeline itself keeps running; only the agents lose their hands.
#
#   scripts/stop_agents.sh            stop and confirm
#   scripts/stop_agents.sh --dry-run  show what would be stopped
set -u
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1
MCP_PORT=8000
WAIT_SECONDS=15

sentinel_pids() {   # processes run as `python -m msight_agent.sentinel ...`: matched on exact argv entries,
                    # so a shell or editor whose command line merely mentions it is never signalled
    local pid
    for pid in $(pgrep -f 'msight_agent\.sentinel' 2>/dev/null); do
        [[ $pid == "$$" ]] && continue
        tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null \
            | awk 'prev == "-m" && $0 == "msight_agent.sentinel" { found = 1 } { prev = $0 } END { exit !found }' \
            && echo "$pid"
    done
}

mcp_pids() {        # whatever listens on :8000, but only if it is our MCP server
    local pid
    for pid in $(lsof -t -iTCP:"$MCP_PORT" -sTCP:LISTEN 2>/dev/null); do
        grep -qa 'msight_agent.mcp_server' "/proc/$pid/cmdline" 2>/dev/null && echo "$pid"
    done
}

stop() {            # stop <label> <pids...>
    local label=$1; shift
    if [[ $# -eq 0 ]]; then echo "$label: not running"; return; fi
    if (( DRY_RUN )); then echo "$label: would send SIGTERM to $*"; return; fi
    echo "$label: sending SIGTERM to $*"
    kill -TERM "$@" 2>/dev/null
}

if systemctl is-active --quiet msight-sentinel 2>/dev/null; then
    if (( DRY_RUN )); then echo "sentinel (systemd): would run: sudo systemctl stop msight-sentinel"
    else echo "sentinel (systemd): stopping"; sudo systemctl stop msight-sentinel; fi
fi
stop "sentinel" $(sentinel_pids)
stop "MCP server :$MCP_PORT" $(mcp_pids)
(( DRY_RUN )) && exit 0

for _ in $(seq "$WAIT_SECONDS"); do
    [[ -z "$(sentinel_pids)" && -z "$(lsof -t -iTCP:"$MCP_PORT" -sTCP:LISTEN 2>/dev/null)" ]] && break
    sleep 1
done

status=0
if [[ -n "$(sentinel_pids)" ]]; then echo "FAILED: sentinel still running ($(sentinel_pids))"; status=1
else echo "OK: sentinel is down"; fi
if [[ -n "$(lsof -t -iTCP:"$MCP_PORT" -sTCP:LISTEN 2>/dev/null)" ]]; then
    echo "FAILED: something still listens on :$MCP_PORT"; status=1
else echo "OK: nothing listens on :$MCP_PORT, so no agent can call a pipeline tool"; fi
exit $status
