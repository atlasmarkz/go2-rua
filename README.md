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
