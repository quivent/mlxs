#!/usr/bin/env bash
# sentinel.sh — the outside layer.
#
# Pure POSIX-shell. No Python deps. Survives mlxs melting.
# Polls the cell mesh; if everything is silent past TTL, escalates.
#
# This is the layer that answers "what fixes the fixer when the fixer
# is broken." Its only job is to notice silence and escalate.

set -u

CELL_DIR="${HOME}/.mlx/cells"
LOG_DIR="${HOME}/.mlx/logs"
LOG="${LOG_DIR}/sentinel.log"
INTERVAL="${SENTINEL_INTERVAL:-30}"      # seconds between polls
SILENCE_TTL="${SENTINEL_TTL:-300}"        # all cells silent this long → escalate

NOTIFY_CMD="${SENTINEL_NOTIFY:-}"
if [ -z "${NOTIFY_CMD}" ]; then
    if command -v osascript >/dev/null 2>&1; then
        NOTIFY_CMD='osascript -e "display notification \"mlxs cells silent\" with title \"sentinel\""'
    elif command -v notify-send >/dev/null 2>&1; then
        NOTIFY_CMD='notify-send "sentinel" "mlxs cells silent"'
    else
        NOTIFY_CMD='true'
    fi
fi

mkdir -p "$CELL_DIR" "$LOG_DIR"

log() { printf '%s  %s\n' "$(date -Iseconds 2>/dev/null || date)" "$*" >>"$LOG"; }

now() { date +%s; }

# Read the most recent ts across all cell heartbeat files.
# Returns 0 if no cells reporting.
freshest_beat() {
    local newest=0 f ts
    for f in "$CELL_DIR"/*.jsonl; do
        [ -f "$f" ] || continue
        ts=$(tail -n1 "$f" 2>/dev/null \
             | sed -n 's/.*"ts":[[:space:]]*\([0-9]*\)[.,].*/\1/p; s/.*"ts":[[:space:]]*\([0-9]*\).*/\1/p' \
             | head -n1)
        [ -z "$ts" ] && continue
        if [ "$ts" -gt "$newest" ]; then
            newest=$ts
        fi
    done
    printf '%s\n' "$newest"
}

log "sentinel start  interval=${INTERVAL}s  silence_ttl=${SILENCE_TTL}s  cell_dir=${CELL_DIR}"

while :; do
    n=$(now)
    f=$(freshest_beat)
    if [ "$f" -eq 0 ]; then
        log "no cells reporting"
    else
        age=$((n - f))
        if [ "$age" -gt "$SILENCE_TTL" ]; then
            log "ALL CELLS SILENT for ${age}s — escalating"
            eval "$NOTIFY_CMD" >/dev/null 2>&1 || true
            if command -v mlx >/dev/null 2>&1; then
                mlx watchdog start >/dev/null 2>&1 || true
            fi
        fi
    fi
    sleep "$INTERVAL"
done
