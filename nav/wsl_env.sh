#!/usr/bin/env bash
# Python 3.11 environment for the MultINav trial: MolmoSpaces (pinned checkout) with MuJoCo, MultINav, ONNX Runtime.
set -euo pipefail
B=$HOME/multinav
UV=$HOME/.local/bin/uv
[ -x "$B/venv/bin/python" ] || "$UV" venv -q --python 3.11 "$B/venv"
# evdev (keyboard input, via pynput) builds from source and needs kernel headers; headless runs do not use it.
echo "evdev; sys_platform == 'never'" > "$B/overrides.txt"
"$UV" pip install --python "$B/venv/bin/python" --override "$B/overrides.txt" -e "$B/src/molmospaces[mujoco]" -e "$B/src/MultINav" onnxruntime
"$B/venv/bin/python" -c "
import mujoco, torch, onnxruntime, molmo_spaces, multinav
print('mujoco', mujoco.__version__, '| torch', torch.__version__, '| onnxruntime', onnxruntime.__version__)
"
du -sh "$B/venv"
echo ENV DONE
