"""Check an episode's house with the Go2 in it: door joint, collision bits, contacts at the start, top-down picture.

    MUJOCO_GL=egl python probe_scene.py 103 <out_dir>
"""

import collections
from pathlib import Path
import sys

import imageio
import mujoco
import numpy as np

import go2_house

episode = go2_house.load_episode(int(sys.argv[1]))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
robot = go2_house.Walker(episode)
m, d = robot.model, robot.data
print("bodies", m.nbody, "geoms", m.ngeom, "dof", m.nv, "| object poses not applied:", robot.missing)

door = episode["interactive_nav"]["interactions"][0]
joint = m.joint(door["joint_name"])
dof = joint.dofadr[0]
print("door joint range", joint.range, "damping", m.dof_damping[dof], "frictionloss", m.dof_frictionloss[dof],
      "stiffness", m.jnt_stiffness[joint.id], "armature", m.dof_armature[dof])
root = m.body(door["object_name"]).id


def under(body, top):
    while body:
        if body == top:
            return True
        body = m.body_parentid[body]
    return False


door_root = m.body_parentid[root] or root
print("door root", m.body(door_root).name)
for body in range(m.nbody):
    if under(body, door_root):
        bits = collections.Counter((int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
                                   for g in range(m.ngeom) if m.geom_bodyid[g] == body)
        print(f"  body {m.body(body).name[-38:]:38s} mass {m.body_mass[body]:6.2f} geoms(contype, conaffinity)",
              dict(bits), "joints", int(m.body_jntnum[body]))
scene_bits = collections.Counter((int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in range(m.ngeom))
print("all geoms (contype, conaffinity):", dict(scene_bits))


def touching():
    names = collections.Counter()
    for c in d.contact[:d.ncon]:
        a, b = (m.body(m.geom_bodyid[g]).name for g in c.geom)
        if a.startswith("robot/") != b.startswith("robot/"):
            names[(a, b)] += 1
    return dict(names)


print("robot contacts at start:", touching())
for _ in range(100):
    robot.step([0, 0, 0])
print("after standing 2 s: height", round(float(d.xpos[robot.base][2]), 3), "fallen", bool(robot.fallen),
      "moved", np.round(robot.xy - np.array(episode['task']['robot_base_pose'][:2]), 3))
print("robot contacts now:", touching())

robot.reset()
target = d.xpos[m.body(episode["task"]["pickup_obj_name"]).id]
steps = episode["interactive_nav"]["oracle_plan"]["steps"]
marks = [(robot.xy, (0, 1, 0, 1)), (steps[0]["goal_point"][:2], (1, 1, 0, 1)),
         (steps[2]["goal_point"][:2], (0, 0, 1, 1)), (target[:2], (1, 0, 0, 1))]
print("target position", np.round(target, 2), "door position", np.round(d.xpos[root], 2))
renderer = mujoco.Renderer(m, 960, 1280)
camera = mujoco.MjvCamera()
camera.lookat[:] = [(robot.xy[0] + target[0]) / 2, (robot.xy[1] + target[1]) / 2, 0]
camera.distance, camera.elevation, camera.azimuth = 7.5, -89, 90
for g in range(m.ngeom):                               # hide ceilings in the top view
    if "ceiling" in (m.geom(g).name or "").lower() or "ceiling" in m.body(m.geom_bodyid[g]).name.lower():
        m.geom_rgba[g, 3] = 0
renderer.update_scene(d, camera)
for xy, rgba in marks:
    scene = renderer.scene
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.09, 0, 0], [*xy, 2.2],
                        np.eye(3).flatten(), rgba)
    scene.ngeom += 1
imageio.imwrite(out / "top.png", renderer.render())
renderer.update_scene(d, go2_house.CAMERA)
imageio.imwrite(out / "head.png", renderer.render())
print("wrote", out / "top.png", out / "head.png")
