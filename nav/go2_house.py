"""One MultINav episode's ProcTHOR house with the trained Go2 in it (instead of the benchmark's RB-Y1)."""

import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import play  # noqa: E402

HOME = Path.home() / "multinav"
GO2_DIR = ROOT / "runs" / "go2_mjcf"      # written by nav/export_go2.py
CAMERA = "robot/head"


def load_episode(index, domain="channel"):
    return json.load(open(HOME / "data" / f"{domain}.json"))[index]


def build(episode):
    house = HOME / "assets/scenes/procthor-10k-val" / f"val_{episode['house_index']}.xml"
    scene = mujoco.MjSpec.from_file(str(house))
    robot = mujoco.MjSpec.from_file(str(GO2_DIR / "go2.xml"))
    # a forward camera on the head; position and field of view are choices of this trial, not Unitree's calibration
    robot.body("base_link").add_camera(name="head", pos=[0.33, 0, 0.07], xyaxes=[0, -1, 0, 0, 0, 1], fovy=90)
    scene.attach(robot, prefix="robot/", frame=scene.worldbody.add_frame())
    # physics settings stay the house's own (2 ms, elliptic cone), which is what the benchmark simulates with;
    # the gait was trained with 5 ms and a pyramidal cone
    scene.visual.global_.offwidth, scene.visual.global_.offheight = 1280, 960
    return scene.compile()


class Walker(play.Go2):
    """The trained walking policy, placed in the house as the episode describes it."""

    def __init__(self, episode, model=None):
        self.episode = episode
        super().__init__(ROOT / "models" / "go2_flat", model=model or build(episode))

    def reset(self):
        super().reset()
        m, d, changes = self.model, self.data, self.episode["scene_modifications"]
        self.missing = []
        for name, pose in changes["object_poses"].items():
            body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if body >= 0 and m.body_jntnum[body] and m.jnt_type[m.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE:
                q = m.jnt_qposadr[m.body_jntadr[body]]
                d.qpos[q:q + 7] = pose
            else:
                self.missing.append(name)
        for state in changes["articulation_states"]:
            joint = m.joint(state["joint_name"])
            d.qpos[joint.qposadr[0]] = state["position"]
        x, y, _, w, _, _, z = self.episode["task"]["robot_base_pose"]
        d.qpos[self.root_q:self.root_q + 7] = [x, y, play.BASE_HEIGHT, w, 0, 0, z]
        mujoco.mj_forward(m, d)

    @property
    def xy(self):
        return self.data.xpos[self.base][:2].copy()

    @property
    def yaw(self):
        r = self.data.xmat[self.base].reshape(3, 3)
        return float(np.arctan2(r[1, 0], r[0, 0]))
