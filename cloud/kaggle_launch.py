"""Push the Go2 training job to a private Kaggle kernel, check it, fetch its outputs.

Needs the kaggle CLI and the user's own Kaggle API token; this script never reads or prints the token.

    KAGGLE_USERNAME=<name> python cloud/kaggle_launch.py push [--iterations 2000]
    KAGGLE_USERNAME=<name> python cloud/kaggle_launch.py status
    KAGGLE_USERNAME=<name> python cloud/kaggle_launch.py fetch   # -> runs/kaggle/<time>/
"""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SLUG = "go2-gait"
REPO_COMMIT = "9a8e1313c762e7f21ca9543950c8323a7d24e230"    # unitreerobotics/unitree_rl_mjlab, 2026-12-10


def kaggle(*args):
    exe = os.environ.get("KAGGLE_EXE") or shutil.which("kaggle")
    if not exe:
        raise SystemExit("kaggle CLI not found (pip install kaggle, or set KAGGLE_EXE)")
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def make_job(a, out):
    if git("status", "--porcelain", "--", "cloud", "sim"):
        raise SystemExit("commit cloud/ and sim/ first: the run must name a commit")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"commit {commit[:7]} is not on GitHub yet: push it first")
    return {"commit": commit, "repo_commit": REPO_COMMIT, "num_envs": a.num_envs, "iterations": a.iterations,
            "seed": a.seed, "train_hours": a.train_hours, "out": out}


def job_source(job):
    """cloud/job.py with JOB and sim/export.py written in."""
    source = (ROOT / "cloud/job.py").read_text(encoding="utf-8")
    export = base64.b64encode((ROOT / "sim/export.py").read_bytes()).decode()
    for marker, line in (("JOB = {}  # written by the launcher", "JOB = " + repr(job)),
                         ('EXPORT = ""  # written by the launcher (sim/export.py, base64)', f'EXPORT = "{export}"')):
        assert marker in source
        source = source.replace(marker, line, 1)
    compile(source, "job.py", "exec")        # fail here, not on the worker
    return source


def add_job_arguments(p):
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-hours", type=float, default=5.0)


def push(a, kernel):
    status = kaggle("kernels", "status", kernel)
    if re.search(r"QUEUED|RUNNING", status):
        raise SystemExit(f"{kernel} is busy: {status}")
    job = make_job(a, "/kaggle/working")
    source = job_source(job)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "job.py").write_text(source, encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps({
            "id": kernel, "title": SLUG, "code_file": "job.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}, indent=1))
        out = kaggle("kernels", "push", "-p", d)
    print(out)
    if "successfully pushed" not in out:
        raise SystemExit("NOT PUSHED")
    print("PUSHED", json.dumps(job))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["push", "status", "fetch"])
    add_job_arguments(p)
    a = p.parse_args()
    name = os.environ.get("KAGGLE_USERNAME", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit("set KAGGLE_USERNAME to the Kaggle account name")
    kernel = f"{name}/{SLUG}"
    if a.action == "push":
        push(a, kernel)
    elif a.action == "status":
        print(kaggle("kernels", "status", kernel))
    else:
        to = ROOT / "runs/kaggle" / time.strftime("%Y%m%d-%H%M%S")
        to.mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", kernel, "-p", str(to)))
        print("FETCHED", to)


if __name__ == "__main__":
    main()
