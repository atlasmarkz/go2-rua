"""Run the trained Go2 policy in plain MuJoCo (no mjlab, no GPU needed).

    python sim/play.py                      # interactive window: arrows drive, , and . step sideways, space stops
    python sim/play.py --video go2.mp4      # render a scripted 16 s drive (also writes a GIF next to it)
    python sim/play.py --check              # compare observations and actions with mjlab's recorded rollout

Files come from models/go2_flat/ (policy.onnx, go2_flat.mjb, rollout.npz), written by sim/export.py.
The mujoco version must match the one that wrote go2_flat.mjb (see requirements-play.txt).
"""

import argparse
import faulthandler
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
CONTROL_DT = 0.02              # the policy runs at 50 Hz (4 physics steps of 0.005 s in the training scene)
PHASE_PERIOD = 0.6             # gait clock in the observation
BASE_HEIGHT = 0.32
# scripted drive for --video: (seconds, forward m/s, left m/s, turn-left rad/s)
SCRIPT = [(2, 0, 0, 0), (4, 0.8, 0, 0), (4, 0.5, 0, 0.8), (3, 0, 0.4, 0), (3, 0, 0, 0)]


class Go2:
    def __init__(self, model_dir, model=None):
        # model: another scene holding the same robot under the "robot/" prefix (nav/); default is the training scene
        self.model = model or mujoco.MjModel.from_binary_path(str(model_dir / "go2_flat.mjb"))
        self.data = mujoco.MjData(self.model)
        self.decimation = round(CONTROL_DT / self.model.opt.timestep)
        self.session = ort.InferenceSession(str(model_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.input = self.session.get_inputs()[0].name
        names = meta["joint_names"].split(",")
        self.default = np.array(meta["default_joint_pos"].split(","), float)
        self.scale = np.array(meta["action_scale"].split(","), float)
        if self.scale.size == 1:
            self.scale = np.repeat(self.scale, len(names))
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in names]
        assert min(joints) >= 0, "joint names of the policy are not in the model"
        self.qadr = self.model.jnt_qposadr[joints]
        self.vadr = self.model.jnt_dofadr[joints]
        acts = {int(self.model.actuator_trnid[i, 0]): i for i in range(self.model.nu)}
        self.act = [acts[j] for j in joints]
        free = next(j for j in np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
                    if self.model.body(self.model.jnt_bodyid[j]).name.startswith("robot/"))   # not a loose object
        self.root_q = int(self.model.jnt_qposadr[free])
        self.base = int(self.model.jnt_bodyid[free])
        gyro = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
        self.gyro = slice(self.model.sensor_adr[gyro], self.model.sensor_adr[gyro] + 3)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        q = self.root_q
        self.data.qpos[q:q + 7] = [0, 0, BASE_HEIGHT, 1, 0, 0, 0]
        self.data.qpos[self.qadr] = self.default
        self.data.ctrl[self.act] = self.default
        self.action = np.zeros(len(self.act), np.float32)
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)

    def observe(self, command):
        d = self.data
        rot = d.xmat[self.base].reshape(3, 3)
        gravity = rot.T @ np.array([0.0, 0.0, -1.0])
        angle = 2 * np.pi * ((self.steps * CONTROL_DT) % PHASE_PERIOD) / PHASE_PERIOD
        moving = np.linalg.norm(command[:2]) + abs(command[2]) > 0.1
        phase = [np.sin(angle), np.cos(angle)] if moving else [0.0, 0.0]
        return np.concatenate([d.sensordata[self.gyro], gravity, command, phase, d.qpos[self.qadr] - self.default,
                               d.qvel[self.vadr], self.action]).astype(np.float32)

    def act_on(self, obs):
        return self.session.run(None, {self.input: obs[None]})[0][0].astype(np.float32)

    def step(self, command):
        self.action = self.act_on(self.observe(np.asarray(command, float)))
        self.data.ctrl[self.act] = self.default + self.scale * self.action
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)   # sensors and body poses of the new state
        self.steps += 1

    @property
    def fallen(self):
        return self.data.xmat[self.base].reshape(3, 3)[2, 2] < np.cos(np.radians(70))


def check(robot, model_dir):
    """Feed mjlab's recorded states through this file's observation code and the policy."""
    r = np.load(model_dir / "rollout.npz")
    obs_error, action_error = [], []
    for k in range(len(r["obs"])):
        robot.data.qpos[:] = r["qpos"][k]
        robot.data.qvel[:] = r["qvel"][k]
        robot.steps = int(r["episode_step"][k])
        robot.action = r["action"][k - 1].astype(np.float32) if robot.steps else np.zeros(len(robot.act), np.float32)
        mujoco.mj_forward(robot.model, robot.data)
        obs = robot.observe(r["command"][k].astype(float))
        obs_error.append(np.abs(obs - r["obs"][k]))
        action_error.append(np.abs(robot.act_on(r["obs"][k]) - r["action"][k]))
    obs_error, action_error = np.stack(obs_error), np.stack(action_error)
    names = [("ang_vel", 0, 3), ("gravity", 3, 6), ("command", 6, 9), ("phase", 9, 11), ("joint_pos", 11, 23),
             ("joint_vel", 23, 35), ("last_action", 35, 47)]
    print(f"{len(obs_error)} recorded steps; largest difference per observation term:")
    for n, i, j in names:
        print(f"  {n:12s} {obs_error[:, i:j].max():.5f}")
    print(f"  policy action {action_error.max():.5f} (on mjlab's own observations)")


def video(robot, path):
    import imageio

    width, height = 960, 540
    robot.model.vis.global_.offwidth, robot.model.vis.global_.offheight = width, height
    renderer = mujoco.Renderer(robot.model, height, width)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.4, -18, 120
    frames, fell = [], False
    for seconds, *command in SCRIPT:
        for _ in range(int(seconds * 50)):
            robot.step(command)
            fell |= bool(robot.fallen)
            if robot.steps % 2 == 0:       # 25 frames per second
                camera.lookat[:] = robot.data.xpos[robot.base]
                renderer.update_scene(robot.data, camera)
                frames.append(renderer.render())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=25)
    imageio.mimsave(path.with_suffix(".gif"), [f[::2, ::2] for f in frames[::2]], duration=80, loop=0)
    end = robot.data.xpos[robot.base]
    print(f"wrote {path} and {path.with_suffix('.gif')}; fell: {fell}; final position x={end[0]:.2f} y={end[1]:.2f}")


def view(robot):
    import mujoco.viewer

    command = np.zeros(3)

    def key(code):
        step = {265: (0.2, 0, 0), 264: (-0.2, 0, 0), 263: (0, 0, 0.2), 262: (0, 0, -0.2),
                ord(","): (0, 0.2, 0), ord("."): (0, -0.2, 0)}
        if code == 32:
            command[:] = 0
        elif code in step:
            command[:] = np.clip(command + step[code], [-0.5, -0.5, -0.8], [1.0, 0.5, 0.8])
        else:
            return
        print(f"forward {command[0]:+.1f} m/s  left {command[1]:+.1f} m/s  turn {command[2]:+.1f} rad/s")

    # Closing the window destroys the viewer from its own thread, even while this loop is using it, which ends in an
    # access violation. So the destroy is made to wait until the loop is between uses. (_Simulate is private to
    # mujoco.viewer: check this when the mujoco version changes.)
    guard, destroy = threading.Lock(), mujoco.viewer._Simulate.destroy

    def destroy_between_uses(simulate):
        with guard:
            destroy(simulate)

    mujoco.viewer._Simulate.destroy = destroy_between_uses

    window = mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=key)
    try:
        window.cam.distance, window.cam.elevation, window.cam.azimuth = 2.4, -18, 120
        while True:
            start = time.perf_counter()
            with guard:
                if not window.is_running():
                    break
                with window.lock():
                    robot.step(command)
                    if robot.fallen:
                        robot.reset()
                    window.cam.lookat[:] = robot.data.xpos[robot.base]
                window.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - start)))
    finally:
        with guard:
            if window.is_running():     # left by Ctrl+C or an error: ask the window to close
                window.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=str(ROOT / "models" / "go2_flat"))
    p.add_argument("--video")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    faulthandler.enable()      # show where the viewer was if it crashes natively
    model_dir = Path(a.model_dir)
    robot = Go2(model_dir)
    if a.check:
        check(robot, model_dir)
    elif a.video:
        video(robot, a.video)
    else:
        view(robot)


if __name__ == "__main__":
    main()
