"""Can the Go2 (no arm) do a MultINav door episode? Three scripted walks in the same house, with video.

    MUJOCO_GL=egl python trial.py <out_dir>

open     benchmark episode 468: same start and target as 103, door already open
closed   benchmark episode 103: door closed, the Go2 walks into it from where the episode starts it
farside  NOT a benchmark episode: 103's house with the Go2 put on the other side of the closed door

The steering uses the simulator's true position (no perception, no planner): this tests the body, not an agent.
"""

import json
from pathlib import Path
import sys

import imageio
import mujoco
import numpy as np

import go2_house

# Waypoints (x, y) in the house frame. The doorway spans y 3.52..4.46 at x 5.5 with the hinge at y 4.45; on the far
# side a table leg stands at x 4.81, y 3.99, leaving 0.65 m to the door face, less than the length of the Go2.
THROUGH = [(5.95, 3.95), (5.10, 4.08), (4.95, 4.65)]
RUNS = {
    "open": {"episode": 468, "path": THROUGH},
    "closed": {"episode": 103, "path": THROUGH},
    "farside": {"episode": 103, "start": (4.75, 4.52, -0.4), "path": [(5.15, 4.18), (6.25, 3.95)]},
}
DOOR_JOINT = "doorway_06578a8f61a612b28999ce2f14b6e2c7_1_2_4_doorwaydoor7joint0_0"
LIMIT_S = 40


def steer(robot, target):
    delta = np.asarray(target) - robot.xy
    error = (np.arctan2(delta[1], delta[0]) - robot.yaw + np.pi) % (2 * np.pi) - np.pi
    return [0.6 * max(0.0, np.cos(error)), 0.0, float(np.clip(2.0 * error, -0.8, 0.8))], float(np.linalg.norm(delta))


class Judge:
    """MultINav's success test for this episode, with the Go2's own head camera."""

    def __init__(self, robot):
        m = robot.model
        self.robot = robot
        self.target = m.body(robot.episode["task"]["pickup_obj_name"]).id
        self.geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[self.target]]
        self.renderer = mujoco.Renderer(m, 240, 320)
        self.renderer.enable_segmentation_rendering()

    def __call__(self):
        d = self.robot.data
        distance = float(np.linalg.norm(d.xpos[self.target][:2] - self.robot.xy))
        self.renderer.update_scene(d, go2_house.CAMERA)
        seg = self.renderer.render()
        pixels = int((np.isin(seg[..., 0], self.geoms) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum())
        return distance, pixels


def run(name, spec, out):
    episode = go2_house.load_episode(spec["episode"])
    robot = go2_house.Walker(episode)
    m, d = robot.model, robot.data
    if "start" in spec:
        x, y, yaw = spec["start"]
        d.qpos[robot.root_q:robot.root_q + 7] = [x, y, 0.32, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
    for g in range(m.ngeom):                           # ceilings off, for the view from above
        if "ceiling" in m.body(m.geom_bodyid[g]).name.lower() or "ceiling" in m.geom(g).name.lower():
            m.geom_rgba[g, 3] = 0
    door = m.joint(DOOR_JOINT)
    judge = Judge(robot)
    view, head = mujoco.Renderer(m, 368, 480), mujoco.Renderer(m, 368, 480)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [5.35, 4.1, 0]
    camera.distance, camera.elevation, camera.azimuth = 5.2, -89, 90      # straight down: walls hide nothing
    frames, waypoint, first_met, settled, fell = [], 0, None, 0, False
    door_start = float(d.qpos[door.qposadr[0]])
    for step in range(LIMIT_S * 50):
        path = spec["path"]
        if waypoint < len(path):
            command, remaining = steer(robot, path[waypoint])
            if remaining < 0.2:
                waypoint += 1
        else:                                          # at the end: turn towards the target and stop
            delta = d.xpos[judge.target][:2] - robot.xy
            error = (np.arctan2(delta[1], delta[0]) - robot.yaw + np.pi) % (2 * np.pi) - np.pi
            command = [0.0, 0.0, float(np.clip(2.0 * error, -0.8, 0.8))] if abs(error) > 0.2 else [0.0, 0.0, 0.0]
            settled += abs(error) <= 0.2
        robot.step(command)
        fell |= bool(robot.fallen)
        if step % 5 == 0 and first_met is None and "start" not in spec:
            distance, pixels = judge()
            if distance < 1.5 and pixels > 0:          # met in passing; the result is judged where it stops
                first_met = step / 50
        if step % 5 == 0:                              # 10 frames per second
            view.update_scene(d, camera)
            head.update_scene(d, go2_house.CAMERA)
            frames.append(np.concatenate([view.render(), head.render()], axis=1))
        if settled >= 100:                             # stood facing the target for 2 s
            break
    distance, pixels = judge()
    imageio.mimsave(out / f"{name}.mp4", frames, fps=10)
    imageio.imwrite(out / f"{name}_end.png", frames[-1])
    imageio.mimsave(out / f"{name}.gif", [f[::2, ::2] for f in frames[::3]], duration=300, loop=0)
    result = {"run": name, "episode": spec["episode"], "benchmark_episode": "start" not in spec,
              "success": bool(distance < 1.5 and pixels > 0) if "start" not in spec else None,
              "condition_first_met_s": first_met, "reached_end_of_path": waypoint == len(spec["path"]),
              "sim_seconds": (step + 1) / 50, "door_open_rad_start": round(door_start, 2),
              "door_open_rad_end": round(float(d.qpos[door.qposadr[0]]), 2), "distance_to_target_m": round(distance, 2),
              "target_pixels_of_76800": pixels, "end_xy": np.round(robot.xy, 2).tolist(), "fell": fell}
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(RUNS)
    for name in names:
        run(name, RUNS[name], out)
