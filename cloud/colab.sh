#!/usr/bin/env bash
# Run the Go2 training job (cloud/job.py) on a Colab T4 through the signed-in `colab` CLI.
#
#   bash cloud/colab.sh push [iterations]   # T4 session (reused if it exists), job started in the background on the VM
#   bash cloud/colab.sh status
#   bash cloud/colab.sh watch               # keep the session alive; when the job ends, fetch and release the VM
#   bash cloud/colab.sh fetch | stop
#
# Colab drops a session about 30 minutes after its last code execution even while a background job runs, hence `watch`.
set -euo pipefail
export MSYS_NO_PATHCONV=1            # Git Bash on Windows would rewrite /content/... into a local path
cd "$(dirname "$0")/.."
S=go2-gait
PY=${PYTHON:-python}
TMP=runs/colab-files
mkdir -p "$TMP"

run_file() { colab exec -s "$S" -f "$1" --timeout 300; }

cat > "$TMP/start.py" <<'PYEOF'
import os, subprocess
os.makedirs("/content/out", exist_ok=True)
p = subprocess.Popen(["nice", "-n", "5", "python3", "-u", "/content/job.py"],
                     stdout=open("/content/out/job.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
print("STARTED pid", p.pid)
PYEOF

cat > "$TMP/status.py" <<'PYEOF'
import os, re, subprocess
alive = subprocess.run("pgrep -f /content/job.py", shell=True, capture_output=True).returncode == 0
print("JOB_STATE", "RUNNING" if alive else "EXITED")
if os.path.exists("/content/out/job.log"):
    print("".join(open("/content/out/job.log", errors="replace").readlines()[-4:]))
if os.path.exists("/content/out/train.log"):
    text = open("/content/out/train.log", errors="replace").read()
    for label in ("Learning iteration", "Iteration time", "Mean reward", "Mean episode length", "ETA"):
        found = re.findall(label + "[^\n]*", text)
        if found:
            print(found[-1].strip())
PYEOF

fetch() {
  printf '%s\n' 'import subprocess' \
    'print(subprocess.run("tar -czf /content/out.tgz -C /content out", shell=True, capture_output=True, text=True).stderr[-300:])' > "$TMP/pack.py"
  run_file "$TMP/pack.py"
  DEST=runs/colab/$(date +%Y%m%d-%H%M%S)
  mkdir -p "$DEST"
  colab download -s "$S" /content/out.tgz "$DEST/out.tgz"
  tar -xzf "$DEST/out.tgz" -C "$DEST"
  echo "FETCHED $DEST/out"
}

case "${1:-}" in
  push)
    ITER=${2:-2000}
    "$PY" - "$ITER" "$TMP/job.py" <<'PYEOF'
import argparse, sys
sys.path.insert(0, "cloud")
import kaggle_launch as k
a = argparse.Namespace(num_envs=4096, iterations=int(sys.argv[1]), seed=42, train_hours=5.0)
job = k.make_job(a, "/content/out")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(k.job_source(job))
print("JOB", job)
PYEOF
    colab sessions 2>/dev/null | grep -q "\[$S\]" || colab new -s "$S" --gpu T4
    uploaded=
    for attempt in 1 2 3 4 5 6; do                    # a new VM can refuse connections for a while
      colab upload -s "$S" "$TMP/job.py" /content/job.py > "$TMP/upload.log" 2>&1 && { uploaded=1; break; }
      sleep 30
    done
    [ -n "$uploaded" ] || { echo "upload failed: see $TMP/upload.log"; exit 1; }
    run_file "$TMP/start.py"
    ;;
  status) run_file "$TMP/status.py" ;;
  watch)
    failures=0
    while true; do
      if out=$(run_file "$TMP/status.py" 2>&1) && grep -q JOB_STATE <<<"$out"; then
        failures=0
      else
        failures=$((failures + 1))
      fi
      echo "== $(date +%H:%M)"; grep -v "Colab CLI\|colab update\|silence" <<<"$out" || true
      grep -q "JOB_STATE EXITED" <<<"$out" && break
      [ "$failures" -ge 6 ] && { echo "six status checks failed in a row: see 'colab sessions'"; exit 1; }
      sleep $((${EVERY_MIN:-4} * 60))
    done
    fetch
    if ls runs/colab/*/out/summary.json >/dev/null 2>&1 && [ -f "$DEST/out/summary.json" ]; then
      colab stop -s "$S"
      echo DONE; cat "$DEST/out/summary.json"
    else                                              # keep the VM for debugging
      echo "JOB FAILED: the session is still running; read $DEST/out/job.log"; exit 1
    fi
    ;;
  fetch) fetch ;;
  stop) colab stop -s "$S" ;;
  *) echo "usage: bash cloud/colab.sh push [iterations] | status | watch | fetch | stop"; exit 2 ;;
esac
