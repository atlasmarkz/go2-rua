"""Write the Go2 exactly as mjlab builds it for training (actuators, armature, collisions) as plain MJCF, so that
another MuJoCo version and another scene can use the same robot.

    python nav/export_go2.py runs/go2_mjcf        # run from the repository root with mjlab installed (CPU is enough)
"""

from pathlib import Path
import shutil
import sys

import mujoco

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/unitree_rl_mjlab"
sys.path.insert(0, str(UPSTREAM))

from mjlab.entity.entity import Entity  # noqa: E402
from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
robot = Entity(get_go2_robot_cfg())
(out / "go2.xml").write_text(robot.spec.to_xml(), encoding="utf-8")
shutil.copytree(UPSTREAM / "src/assets/robots/unitree_go2/xmls/assets", out / "assets", dirs_exist_ok=True)

model = robot.spec.compile()
print("actuators", model.nu, "joints", model.njnt, "mass", round(float(model.body_mass.sum()), 2))
