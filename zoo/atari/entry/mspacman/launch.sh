#!/usr/bin/env bash
# Register one 10M service per arm on a DSW instance.
set -euo pipefail
host=${1:?usage: launch.sh h100-2|h100 RESULTS_DIRECTORY}
root=${2:?set a per-instance results directory}
case "$host" in
    h100-2) seed=0 ;;
    h100) seed=1 ;;
    *) echo "Unknown instance label: $host" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source_dir=$(git -C "$here" rev-parse --show-toplevel)
py=${LIGHTZERO_PYTHON:-/root/conda_envs/lightzero/bin/python}
ctl=(/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf)
export PYTHONPATH="$source_dir"
mkdir -p "$root"
exec 8>"$root/.launch.lock"
flock -x 8
cd "$source_dir"
shift 2
arms=("$@")
if (( ${#arms[@]} == 0 )); then arms=(control history td30 history_td30); fi
"$py" -m zoo.atari.entry.mspacman.sweep prepare --root "$root" --seed "$seed" --arms "${arms[@]}"
services=()
mkdir -p "$root/services"
for arm in "${arms[@]}"; do
    job="$root/runs/$arm"
    name="lightzero-ms1130-$host-$arm"
    conf="$root/services/$name.conf"
    cat > "$conf.tmp" <<EOF
[program:$name]
command=$py -u $here/supervisor.py --job $job
directory=$source_dir
environment=PYTHONPATH="$source_dir",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1"
autostart=true
autorestart=unexpected
startsecs=3
startretries=8
stopwaitsecs=90
stopsignal=TERM
stopasgroup=true
killasgroup=true
redirect_stderr=true
stdout_logfile=$job/supervisor.log
stdout_logfile_maxbytes=10MB
stdout_logfile_backups=2
EOF
    mv "$conf.tmp" "$conf"
    installed="/etc/dsw/sys_configs/supervisor/conf.d/$name.conf"
    if [[ ! -e "$installed" ]]; then ln -s "$conf" "$installed"; fi
    test "$(readlink -f "$installed")" = "$conf"
    services+=("$name")
done
"${ctl[@]}" reread
"${ctl[@]}" update "${services[@]}"
"${ctl[@]}" status "${services[@]}"
