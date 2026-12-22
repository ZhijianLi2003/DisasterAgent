#!/usr/bin/env bash
# Start local HTTP services in the background; each launcher activates its env.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_ROOT="$PROJECT_ROOT/disasteragent"
LOG_ROOT="$PROJECT_ROOT/cache"
# Keep existing AutoDL deployments manageable after upgrading.
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/disasteragent/services"
if [[ -d "$HOME/autodl-tmp/temp/disasteragent_services" ]]; then
    STATE_DIR="$HOME/autodl-tmp/temp/disasteragent_services"
fi
RAG_GPU_UTIL="${RAG_GPU_UTIL:-0.35}"
RAG_START_DELAY="${RAG_START_DELAY:-5}"
PERCEPTION_READY_TIMEOUT="${PERCEPTION_READY_TIMEOUT:-600}"
RAG_READY_TIMEOUT="${RAG_READY_TIMEOUT:-600}"
ACTION="${1:-start}"
names=(sam3 dtr changeos changemamba_building changemamba_road rag)
labels=("SAM3" "DTR" "ChangeOS" "ChangeMamba Building" "ChangeMamba Road" "RAG Retrieval")
ports=(8769 8765 8766 8767 8768 8008)
log_subdirs=(sam3_tool dtr_tool changeos_tool changemamba_building_tool changemamba_road_tool rag)
launchers=(
    tool/server/on_line/sam3_tool/scripts/start_server.sh
    tool/server/on_line/DTR_tool/scripts/start_server.sh
    tool/server/on_line/ChangeOS_tool/scripts/start_server.sh
    tool/server/on_line/ChangeMamba_tool/building_tool/scripts/start_server.sh
    tool/server/on_line/ChangeMamba_tool/road_tool/scripts/start_server.sh
    rag/start_server.sh
)


# Use the terminal's foreground color throughout; no ANSI color changes.
UI_LINE='------------------------------------------------------------------------------'
UI_RULE='=============================================================================='
ui_note() {
    printf '  [%-8s] %s\n' "$1" "$2"
}
ui_box_row() {
    printf '|  %-72s  |\n' "$1"
}
ui_banner() {
    printf '\n+%s+\n' "${UI_RULE:0:76}"
    ui_box_row ''
    ui_box_row '  ██████╗  ██╗ ███████╗  █████╗  ███████╗ ████████╗ ███████╗ ██████╗    '
    ui_box_row '  ██╔══██╗ ██║ ██╔════╝ ██╔══██╗ ██╔════╝ ╚══██╔══╝ ██╔════╝ ██╔══██╗   '
    ui_box_row '  ██║  ██║ ██║ ███████╗ ███████║ ███████╗    ██║    █████╗   ██████╔╝   '
    ui_box_row '  ██║  ██║ ██║ ╚════██║ ██╔══██║ ╚════██║    ██║    ██╔══╝   ██╔══██╗   '
    ui_box_row '  ██████╔╝ ██║ ███████║ ██║  ██║ ███████║    ██║    ███████╗ ██║  ██║   '
    ui_box_row '  ╚═════╝  ╚═╝ ╚══════╝ ╚═╝  ╚═╝ ╚══════╝    ╚═╝    ╚══════╝ ╚═╝  ╚═╝   '
    ui_box_row ''
    ui_box_row '             █████╗   ██████╗  ███████╗ ███╗   ██╗ ████████╗            '
    ui_box_row '            ██╔══██╗ ██╔════╝  ██╔════╝ ████╗  ██║ ╚══██╔══╝            '
    ui_box_row '            ███████║ ██║  ███╗ █████╗   ██╔██╗ ██║    ██║               '
    ui_box_row '            ██╔══██║ ██║   ██║ ██╔══╝   ██║╚██╗██║    ██║               '
    ui_box_row '            ██║  ██║ ╚██████╔╝ ███████╗ ██║ ╚████║    ██║               '
    ui_box_row '            ╚═╝  ╚═╝  ╚═════╝  ╚══════╝ ╚═╝  ╚═══╝    ╚═╝               '
    ui_box_row ''
    printf '+%s+\n' "${UI_LINE:0:76}"
    ui_box_row '                 Online Perception Tools & RAG Services                 '
    printf '+%s+\n' "${UI_RULE:0:76}"
}

ui_center_row() {
    local text="$1" left padding
    left=$(( (72 - ${#text}) / 2 ))
    printf -v padding '%*s' "$left" ''
    ui_box_row "$padding$text"
}
ui_tool_card() {
    printf '\n+%s+\n' "${UI_LINE:0:76}"
    if [[ "$3" == rag ]]; then
        ui_box_row '         ███   ██   ███    ███ ████ ███  █  █ █  ███ ████  ███          '
        ui_box_row '         █  █ █  █ █      █    █    █  █ █  █ █ █    █    █             '
        ui_box_row '         ███  ████ █ ██    ██  ███  ███  █  █ █ █    ███   ██           '
        ui_box_row '         █ █  █  █ █  █      █ █    █ █  █  █ █ █    █       █          '
        ui_box_row '         █  █ █  █  ███   ███  ████ █  █  ██  █  ███ ████ ███           '
    else
        ui_box_row '███  ████ ███   ███ ████ ███  ███ █  ██  █  █   ███  ██   ██  █     ███ '
        ui_box_row '█  █ █    █  █ █    █    █  █  █  █ █  █ ██ █    █  █  █ █  █ █    █    '
        ui_box_row '███  ███  ███  █    ███  ███   █  █ █  █ █ ██    █  █  █ █  █ █     ██  '
        ui_box_row '█    █    █ █  █    █    █     █  █ █  █ █  █    █  █  █ █  █ █       █ '
        ui_box_row '█    ████ █  █  ███ ████ █     █  █  ██  █  █    █   ██   ██  ████ ███  '
    fi
    ui_box_row ''
    ui_center_row "$1"
    printf '+%s+\n' "${UI_LINE:0:76}"
    ui_box_row "Endpoint: http://127.0.0.1:$2"
    ui_box_row "Log: $4"
    printf '+%s+\n' "${UI_LINE:0:76}"
}

ui_status_border() {
    printf '+-----------------------+------+---------+-----------------------------------+\n'
}
ui_row() {
    if [[ "$ACTION" == status || "$ACTION" == stop ]]; then
        printf '| %-21s | %-4s | %-7s | %-33s |\n' "$1" "$2" "$3" "$4"
    else
        ui_note "$3" "$4"
    fi
}
ui_section() {
    printf '\n  %s\n%s\n' "$1" "$UI_LINE"
}
ui_help() {
    ui_banner
    ui_section 'COMMANDS'
    printf '  bash %s [start|status|stop]\n\n' "${BASH_SOURCE[0]}"
    printf '  %-10s %s\n' 'start' 'Start each service and wait until READY before continuing.'
    printf '  %-10s %s\n' 'status' 'Show service readiness and process information.'
    printf '  %-10s %s\n' 'stop' 'Stop services recorded in the shared state directory.'
    printf '  %-10s %s\n' 'help' 'Show this guide. Also accepts -h and --help.'
    ui_section 'SEQUENTIAL STARTUP'
    printf '  SAM3 -> DTR -> ChangeOS -> ChangeMamba Building -> ChangeMamba Road\n'
    printf '  Each tool must be READY before the next one starts.\n'
    printf '  All five READY -> wait %ss -> start RAG -> wait for RAG readiness.\n' "$RAG_START_DELAY"
    printf '  A failed or timed-out service stops the startup sequence.\n'
    ui_section 'CONDA'
    printf '  Set CONDA_ROOT before start or status. Stop does not require Conda.\n'
    printf '  export CONDA_ROOT="$(conda info --base)"\n'
    ui_section 'SETTINGS'
    printf '  %-27s %-10s %s\n' 'VARIABLE' 'DEFAULT' 'PURPOSE'
    printf '  %-27s %-10s %s\n' 'RAG_START_DELAY' '5' 'Extra wait before RAG (seconds).'
    printf '  %-27s %-10s %s\n' 'PERCEPTION_READY_TIMEOUT' '600' 'Readiness timeout per tool (seconds).'
    printf '  %-27s %-10s %s\n' 'RAG_READY_TIMEOUT' '600' 'RAG readiness timeout (seconds).'
    printf '  %-27s %-10s %s\n' 'RAG_GPU_UTIL' '0.35' 'RAG GPU memory utilization.'
    printf '\n  Output uses one terminal color, with no color changes.\n'
    printf '  Logs: %s\n  PIDs: %s/pids\n' "$LOG_ROOT" "$STATE_DIR"
    printf '%s\n\n' "$UI_RULE"
}

case "$ACTION" in
    -h|--help|help) ui_help; exit 0 ;;
    start|status|stop) ;;
    *) ui_note ERROR "Unknown action: $ACTION. Use --help for commands." >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { ui_note ERROR 'Expected at most one action.' >&2; exit 2; }
if [[ "$ACTION" == start ]]; then
    [[ "$RAG_START_DELAY" =~ ^(0|[1-9][0-9]*)$ ]] || { ui_note ERROR 'RAG_START_DELAY must be a non-negative integer.' >&2; exit 2; }
    [[ "$PERCEPTION_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { ui_note ERROR 'PERCEPTION_READY_TIMEOUT must be a positive integer.' >&2; exit 2; }
    [[ "$RAG_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { ui_note ERROR 'RAG_READY_TIMEOUT must be a positive integer.' >&2; exit 2; }
fi
if [[ "$ACTION" != stop ]]; then
    source "$PROJECT_ROOT/scripts/conda_env.sh"
    require_conda_root || exit 1
    PYTHON="$CONDA_ROOT/bin/python"
fi
for command in curl setsid nohup flock; do
    command -v "$command" >/dev/null || { ui_note ERROR "Missing command: $command" >&2; exit 1; }
done
mkdir -p "$STATE_DIR/pids"
exec 9>"$STATE_DIR/control.lock"
flock -n 9 || { ui_note ERROR 'Another service-control command is running.' >&2; exit 1; }
if [[ "$ACTION" == start ]]; then
    for log_subdir in "${log_subdirs[@]}"; do
        mkdir -p "$LOG_ROOT/$log_subdir"
    done
fi

service_ready() {
    curl -fsS --connect-timeout 1 --max-time 2 "http://127.0.0.1:$2/health" 2>/dev/null |
        "$PYTHON" -B -c 'import json,sys; d=json.load(sys.stdin); ready=(d.get("status")=="ok" and d.get("model_loaded") is True and d.get("embeddings_loaded") is True) if sys.argv[1]=="rag" else d.get("status")=="ready"; sys.exit(0 if ready else 1)' "$1" 2>/dev/null
}
wait_until_ready() {
    local timeout="$PERCEPTION_READY_TIMEOUT"
    [[ "$name" != rag ]] || timeout="$RAG_READY_TIMEOUT"
    local began=$SECONDS deadline=$((SECONDS + timeout)) last_update=-15 elapsed
    while true; do
        if ! owned_process; then
            ui_note FAILED "Process exited before readiness. See $log_relative." >&2
            return 1
        fi
        if service_ready "$name" "$port"; then
            ui_note READY "Application startup complete. PID $PID."
            return 0
        fi
        elapsed=$((SECONDS - began))
        if (( SECONDS >= deadline )); then
            ui_note TIMEOUT "Not ready after ${timeout}s. See $log_relative." >&2
            return 1
        fi
        if (( elapsed - last_update >= 15 )); then
            ui_note WAIT "Loading model; ${elapsed}s elapsed (limit: ${timeout}s)."
            last_update=$elapsed
        fi
        sleep 2
    done
}
start_current_service() {
    local pid stamp j
    local -a args=()
    if [[ ! -f "$entry" ]]; then
        ui_note ERROR "Missing launcher: $entry" >&2
        return 1
    fi
    if owned_process; then
        ui_note RUNNING "Found managed process PID $PID. Checking readiness."
        wait_until_ready
        return $?
    fi
    if port_open "$port"; then
        if service_ready "$name" "$port"; then
            ui_note READY 'Existing service is ready; not managed by this script.'
            return 0
        fi
        ui_note ERROR "Port $port is occupied by an unready or unknown service." >&2
        return 1
    fi
    if [[ "$name" == rag ]]; then
        ui_note WAIT "Perception tools ready. Starting RAG in ${RAG_START_DELAY}s."
        sleep "$RAG_START_DELAY"
        for j in 0 1 2 3 4; do
            if ! service_ready "${names[$j]}" "${ports[$j]}"; then
                ui_note FAILED "${labels[$j]} is no longer ready. RAG will not start." >&2
                return 1
            fi
        done
        args=(--gpu_memory_utilization "$RAG_GPU_UTIL")
    fi
    ui_note STARTING 'Starting service in the background.'
    nohup setsid bash "$entry" "${args[@]}" >>"$log_file" 2>&1 < /dev/null 9>&- &
    pid=$!
    if ! stamp="$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null)"; then
        ui_note FAILED "Process exited immediately. See $log_relative." >&2
        return 1
    fi
    printf '%s %s\n' "$pid" "$stamp" > "$pid_file"
    wait_until_ready
}
port_open() {
    "$PYTHON" -B -c 'import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$1"
}
owned_process() {
    local actual
    PID=''
    [[ -r "$pid_file" ]] || return 1
    read -r PID recorded_start < "$pid_file" || return 1
    [[ "$PID" =~ ^[0-9]+$ && "$recorded_start" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$PID" 2>/dev/null || return 1
    actual="$(awk '{print $22}' "/proc/$PID/stat" 2>/dev/null)" || return 1
    [[ "$actual" == "$recorded_start" ]]
}

if [[ "$ACTION" == status || "$ACTION" == stop ]]; then
    ui_status_border
    ui_row 'SERVICE' 'PORT' 'STATE' 'DETAILS'
    ui_status_border
else
    ui_banner "$ACTION"
fi
failed=0
for i in "${!names[@]}"; do
    name="${names[$i]}"
    label="${labels[$i]}"
    port="${ports[$i]}"
    entry="$SERVICE_ROOT/${launchers[$i]}"
    pid_file="$STATE_DIR/pids/$name.pid"
    log_relative="cache/${log_subdirs[$i]}/$name.log"
    log_file="$LOG_ROOT/${log_subdirs[$i]}/$name.log"
    if [[ "$ACTION" == start ]]; then
        ui_tool_card "$label" "$port" "$name" "$log_relative"
    fi
    case "$ACTION" in
        start)
            if ! start_current_service; then
                failed=1
                ui_note ERROR 'Startup halted. Later services were not launched.' >&2
                break
            fi
            ;;
        status)
            if service_ready "$name" "$port"; then
                if owned_process; then owner="PID $PID; managed"; else owner='External; not managed'; fi
                ui_row "$label" "$port" READY "$owner"
            elif owned_process; then
                ui_row "$label" "$port" RUNNING "PID $PID; health not ready"
            elif port_open "$port"; then
                ui_row "$label" "$port" BUSY "Port occupied; health unavailable"
            else
                ui_row "$label" "$port" STOPPED "No listener"
            fi
            ;;
        stop)
            if ! owned_process; then
                ui_row "$label" "$port" SKIPPED "No managed process"
                continue
            fi
            # setsid gives this service and its workers a dedicated process group.
            group="$(ps -o pgid= -p "$PID" | tr -d ' ')"
            if [[ "$group" != "$PID" ]]; then
                ui_row "$label" "$port" ERROR "PID $PID; group mismatch" >&2
                failed=1
                continue
            fi
            stopped_pid="$PID"
            kill -TERM -- "-$PID" 2>/dev/null || true
            for attempt in {1..15}; do
                owned_process || break
                sleep 1
            done
            if owned_process; then
                ui_row "$label" "$port" TIMEOUT "PID $stopped_pid; still running" >&2
                failed=1
            else
                rm -f -- "$pid_file"
                ui_row "$label" "$port" STOPPED "PID $stopped_pid; exited"
            fi
            ;;
    esac
done
if [[ "$ACTION" == status || "$ACTION" == stop ]]; then
    ui_status_border
    exit "$failed"
fi
printf '\n%s\n' "$UI_RULE"
if (( failed != 0 )); then
    ui_note ERROR 'Some services need attention. Review the messages and logs.'
else
    case "$ACTION" in
        start) ui_note DONE 'Startup complete. All six services are ready.' ;;
    esac
fi
printf '  Logs: %s\n' "$LOG_ROOT"
printf '  Commands: start | status | stop | --help\n'
printf '%s\n\n' "$UI_RULE"
exit "$failed"
