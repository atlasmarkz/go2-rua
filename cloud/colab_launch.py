"""Run the Go2 training job (cloud/job.py) on a Colab T4 through the `colab` CLI (uses the user's signed-in CLI).

    python cloud/colab_launch.py push [--iterations 2000]   # new T4 session, job started in the background on the VM
    python cloud/colab_launch.py watch      # keep the session alive; when the job ends, fetch and release the VM
    python cloud/colab_launch.py status | fetch | stop

Colab drops a session about 30 minutes after its last code execution even while a background job runs, hence `watch`.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_launch import ROOT, add_job_arguments, job_source, make_job  # noqa: E402  (one job for both platforms)

SESSION, OUT = "go2-gait", "/content/out"

START = """
import os, subprocess
os.makedirs("/content/out", exist_ok=True)
p = subprocess.Popen(["nice", "-n", "5", "python3", "-u", "/content/job.py"],
                     stdout=open("/content/out/job.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
print("STARTED pid", p.pid)
"""

STATUS = """
import os, re, subprocess
alive = subprocess.run("pgrep -f /content/job.py", shell=True, capture_output=True).returncode == 0
print("RUNNING" if alive else "EXITED")
if os.path.exists("/content/out/job.log"):
    print("".join(open("/content/out/job.log", errors="replace").readlines()[-6:]))
if os.path.exists("/content/out/train.log"):
    text = open("/content/out/train.log", errors="replace").read()
    for label in ("Learning iteration", "Iteration time", "Mean reward", "Mean episode length", "ETA"):
        found = re.findall(label + "[^\\n]*", text)
        if found:
            print(found[-1].strip())
"""


def colab(*args, check=True, timeout=600):
    r = subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                       errors="replace")
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines()
                    if not l.startswith("[colab] ") or "rror" in l)          # drop the update notices
    if check and r.returncode:
        raise SystemExit(f"colab {args[0]} failed ({r.returncode}):\n{out[-3000:]}")
    return out


def exec_code(code, timeout=600):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        return colab("exec", "-s", SESSION, "-f", f.name, "--timeout", "300", timeout=timeout)
    finally:
        os.unlink(f.name)


def push(a):
    job = make_job(a, OUT)
    source = job_source(job)
    if f"[{SESSION}]" not in colab("sessions", check=False):
        print(colab("new", "-s", SESSION, "--gpu", "T4", timeout=900))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(source)
    try:
        for attempt in range(8):                       # a new VM can refuse connections for a while
            try:
                colab("upload", "-s", SESSION, f.name, "/content/job.py", timeout=900)
                break
            except (Exception, SystemExit) as e:
                if attempt == 7:
                    raise
                print("upload failed, retrying in 30 s:", str(e)[-200:])
                time.sleep(30)
    finally:
        os.unlink(f.name)
    print(exec_code(START))
    print("PUSHED colab", job)


def fetch():
    print(exec_code("import subprocess; print(subprocess.run('tar -czf /content/out.tgz -C /content out', shell=True, "
                    "capture_output=True, text=True).stderr[-300:])"))
    dest = ROOT / "runs/colab" / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True)
    colab("download", "-s", SESSION, "/content/out.tgz", str(dest / "out.tgz"), timeout=3600)
    subprocess.run(["tar", "-xzf", "out.tgz"], cwd=dest, check=True)
    print("FETCHED", dest / "out")
    return dest / "out"


def watch(every):
    failures = 0
    while True:
        try:
            out = exec_code(STATUS, timeout=200)
            failures = 0
        except (Exception, SystemExit) as e:
            failures += 1
            out = f"status failed ({failures}): {str(e)[-300:]}"
        print(time.strftime("%H:%M"), out.strip(), flush=True)
        if "EXITED" in out:
            break
        if failures >= 6:
            raise SystemExit("six status checks failed in a row: check `colab sessions`")
        time.sleep(60 * every)
    path = fetch()
    if (path / "summary.json").exists():               # keep the VM for debugging when the job failed
        print(colab("stop", "-s", SESSION, check=False))
        print("DONE", (path / "summary.json").read_text())
    else:
        print("JOB FAILED: the session is still running; read", path / "job.log")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["push", "status", "watch", "fetch", "stop"])
    p.add_argument("--every", type=float, default=4, help="minutes between keep-alive checks")
    add_job_arguments(p)
    a = p.parse_args()
    if a.action == "push":
        push(a)
    elif a.action == "status":
        print(exec_code(STATUS))
    elif a.action == "watch":
        watch(a.every)
    elif a.action == "fetch":
        fetch()
    else:
        print(colab("stop", "-s", SESSION, check=False))


if __name__ == "__main__":
    main()
