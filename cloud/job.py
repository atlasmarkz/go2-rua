"""Train the Go2 velocity policy on a cloud GPU (pushed by cloud/kaggle_launch.py or cloud/colab_launch.py, which fill
JOB and EXPORT).

Outputs in JOB["out"]: policy/ (policy.onnx, last checkpoint, params, tensorboard log), export/ (the compiled
model, per-command evaluation, a rollout for the local check), train.log, summary.json.
"""

import base64
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

JOB = {}  # written by the launcher
EXPORT = ""  # written by the launcher (sim/export.py, base64)

REPO = "https://github.com/unitreerobotics/unitree_rl_mjlab.git"
WORK = "/tmp/go2"                              # the environment stays out of the outputs
START = time.time()


def run(cmd, **kw):
    print(f"[{(time.time() - START) / 60:6.1f} min] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=True, **kw)


def tail(path, lines=60):
    with open(path, errors="replace") as f:
        print("".join(f.readlines()[-lines:]), flush=True)


def main():
    OUT = JOB["out"]
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    repo, venv = f"{WORK}/unitree_rl_mjlab", f"{WORK}/venv"
    run(["git", "clone", "-q", REPO, repo])
    run(["git", "-C", repo, "checkout", "-q", JOB["repo_commit"]])
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    run(["uv", "venv", "-q", "--python", "3.12", venv])
    python = f"{venv}/bin/python"
    run(["uv", "pip", "install", "-q", "--python", python, "-e", repo, "onnxruntime"])
    run([python, "-c", "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name(0))"])

    env = dict(os.environ, MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
    for name in ("PYTHONPATH", "MPLBACKEND"):      # notebook settings that break the venv
        env.pop(name, None)
    train = [python, "scripts/train.py", "Unitree-GO2-Flat", "--env.scene.num-envs", str(JOB["num_envs"]),
             "--agent.max-iterations", str(JOB["iterations"]), "--agent.seed", str(JOB["seed"])]
    log = f"{OUT}/train.log"
    stopped = "completed"
    print(f"[{(time.time() - START) / 60:6.1f} min] $ {' '.join(train)}", flush=True)
    with open(log, "w") as f:
        try:
            subprocess.run(train, cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT, check=True,
                           timeout=JOB["train_hours"] * 3600)
        except subprocess.TimeoutExpired:
            stopped = "time limit"        # the last saved checkpoint is used
        except subprocess.CalledProcessError:
            tail(log, 80)
            raise
    tail(log)

    runs = sorted(glob.glob(f"{repo}/logs/rsl_rl/go2_velocity/*/"))
    assert runs, "training wrote no run directory"
    run_dir = runs[-1]
    checkpoints = sorted(glob.glob(f"{run_dir}model_*.pt"), key=lambda p: int(re.findall(r"(\d+)\.pt$", p)[0]))
    os.makedirs(f"{OUT}/policy", exist_ok=True)
    for path in [checkpoints[-1]] + glob.glob(f"{run_dir}policy.onnx*") + glob.glob(f"{run_dir}events.*"):
        shutil.copy(path, f"{OUT}/policy/")
    shutil.copytree(f"{run_dir}params", f"{OUT}/policy/params", dirs_exist_ok=True)

    with open(f"{WORK}/export.py", "wb") as f:
        f.write(base64.b64decode(EXPORT))
    run([python, f"{WORK}/export.py", "--repo", repo, "--policy", f"{OUT}/policy/policy.onnx", "--out", f"{OUT}/export"],
        env=env)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(dict(JOB, training=stopped, checkpoint=os.path.basename(checkpoints[-1]),
                       minutes=round((time.time() - START) / 60, 1)), f, indent=1)


main()
