# go2-rua

Unitree Go2 gait training (MuJoCo / mjlab) and simulation playback, the first step of the interactive navigation work started in microduck-qwen.

![Go2 walking with the trained policy](media/go2.gif)

## Result (2026-12-22)

Task `Unitree-GO2-Flat` from [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (commit `9a8e131`), PPO, 4096 environments, 2000 iterations, seed 42, one Colab T4, 59 minutes.

Measured in the training simulator: mean velocity over 10 s for each fixed command, skipping the first 2 s. The robot did not fall under any command.

| Command (vx, vy m/s; yaw rad/s) | Measured, iteration 300 | Measured, iteration 2000 |
| :--- | ---: | ---: |
| stand | 0.000 | 0.000 |
| forward 0.5 | 0.478 | 0.449 |
| forward 1.0 | 0.942 | 0.912 |
| backward 0.4 | 0.328 | 0.333 |
| sideways 0.4 | 0.235 | 0.267 |
| turn 0.8 | 0.774 | 0.758 |

Sideways walking reaches only about two thirds of the command, and longer training did not improve the velocity tracking much over iteration 300. One seed, flat ground only, no hardware test.

## Trial: a MultINav-Bench door with the Go2 (2026-12-23)

[MultINav-Bench](https://github.com/ZGCA-HMI-Lab/MultINav) ([paper](https://arxiv.org/abs/2610.17089), preprint) is an interactive object-goal navigation benchmark in MuJoCo (ProcTHOR houses, 3,000 episodes). Its simulated robot is the RB-Y1, a two-arm mobile manipulator. The question here: what happens with the Go2, which has no arm?

![The Go2 walking through the open door (top) and pushing the closed door open from the other side (bottom)](media/go2_door.gif)

One house (ProcTHOR val 415, channel split), one run of each walk:

| Walk | Benchmark episode | Door at start | Result |
| :--- | :--- | :--- | :--- |
| Through the open door | 468 | open | success: stops 0.72 m from the target plant with it in view (9.5 s) |
| Into the closed door | 103 | closed | fail: 40 s of pushing, the door stays at 0° |
| From the other side | none (our variant of 103) | closed | pushes the door to 84° and walks through (8.7 s) |

- The trained gait walks in the house without falling and can push this door open with its body (29 kg leaf, 0.5 N·m joint friction, opens without turning the handle).
- In episode 103 the door opens toward the side the Go2 starts on. The Go2 would have to pull, which it cannot do. How many of the 654 channel episodes that require a door are like this has not been counted.
- MultINav itself does not ask the body to open anything: an `interact` action on a visible object within 1.75 m drives the joint with a virtual force (`force_interaction_runtime.py`). Used that way, an armless robot could do episode 103, but the robot would not be the one opening the door. A study of contact-based interaction would have to filter or modify the episodes.

Limits of this trial:

- Steering is scripted and reads the simulator's true pose: no perception, map, planner or language. It tests the body, not an agent.
- The success test is our own (target within 1.5 m and visible where the robot stops), with a head camera whose position and 90° field of view we chose. MultINav's evaluator was not run, so this is not a benchmark score.
- The house runs with its own physics settings (2 ms, elliptic friction cone); the gait was trained on flat ground with 5 ms and a pyramidal cone.
- Four loose objects could not be posed as the episode specifies; none of them is on the floor along the route.

To run it you need WSL Ubuntu with `uv`, `git`, `curl` and EGL (MolmoSpaces does not support Windows), plus the `.venv` from "Run it" below for the robot export. Downloads: two repositories, 35 MB of episodes, about 7 GB of Python packages and 1.5 GB of THOR objects (3.2 GB unpacked), all into `~/multinav` inside WSL. From the repository root:

```powershell
wsl -d Ubuntu --cd "$PWD" -- bash nav/wsl_fetch.sh
wsl -d Ubuntu --cd "$PWD" -- bash nav/wsl_env.sh
$env:CUDA_VISIBLE_DEVICES=""; $env:MUJOCO_GL="glfw"; $env:PYTHONUTF8="1"; $env:WARP_CACHE_PATH="$PWD\runs\warp-cache"
.venv\Scripts\python nav\export_go2.py runs\go2_mjcf
wsl -d Ubuntu --cd "$PWD" -- bash -c '~/multinav/venv/bin/python nav/fetch_scene.py 415'
wsl -d Ubuntu --cd "$PWD" -- bash -c 'MUJOCO_GL=egl ~/multinav/venv/bin/python nav/trial.py runs/nav'
```

## Run it (Windows, PowerShell)

```powershell
git clone https://github.com/unitreerobotics/unitree_rl_mjlab third_party/unitree_rl_mjlab
git -C third_party/unitree_rl_mjlab checkout 9a8e1313c762e7f21ca9543950c8323a7d24e230
python -m venv .venv
.venv\Scripts\python -m pip install -e third_party/unitree_rl_mjlab onnxruntime imageio imageio-ffmpeg
```

The compiled scene `models/go2_flat/go2_flat.mjb` is not in git. Rebuild it once (CPU is enough):

```powershell
$env:CUDA_VISIBLE_DEVICES=""; $env:MUJOCO_GL="glfw"; $env:PYTHONUTF8="1"; $env:WARP_CACHE_PATH="$PWD\runs\warp-cache"
cd third_party/unitree_rl_mjlab
..\..\.venv\Scripts\python ..\..\sim\export.py --repo . --policy ..\..\models\go2_flat\policy.onnx --out ..\..\runs\rebuild
cd ..\..
copy runs\rebuild\go2_flat.mjb models\go2_flat\
```

Then:

```powershell
.venv\Scripts\python sim\play.py                      # interactive window: arrows drive, , . sideways, space stop
.venv\Scripts\python sim\play.py --video runs\go2.mp4   # scripted 16 s drive
.venv\Scripts\python sim\play.py --check               # observations and actions against the recorded mjlab rollout
```

Playback needs only `requirements-play.txt` once the scene file exists.

## Train again

```bash
bash cloud/colab.sh push 2000     # Colab T4 through the signed-in `colab` CLI
bash cloud/colab.sh watch         # keeps the session alive, fetches the results, releases the VM
```

`python cloud/kaggle_launch.py push|status|fetch` runs the same job (`cloud/job.py`) on Kaggle.

## Layout

- `cloud/` training job and launchers
- `sim/` export (inside mjlab) and playback (plain MuJoCo + ONNX Runtime)
- `models/go2_flat/` final policy, evaluation and a recorded rollout
- `nav/` the MultINav trial: WSL setup, robot export, scene loading and the three walks
