"""Evaluate a trained Go2 policy in mjlab and write what local playback needs (runs where mjlab is installed).

    python sim/export.py --repo third_party/unitree_rl_mjlab --policy <run>/policy.onnx --out <dir>

Writes <dir>/go2_flat.mjb (the compiled model the policy was trained on, nominal parameters), <dir>/eval.json (velocity
tracking per command, falls) and <dir>/rollout.npz (states, observations and actions of one environment, so that
sim/play.py --check can compare its own observation code with mjlab's).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

TASK = "Unitree-GO2-Flat"
# forward (m/s), left (m/s), turn left (rad/s): one environment per command
COMMANDS = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.4, 0.0, 0.0), (0.0, 0.4, 0.0), (0.0, 0.0, 0.8)]
STEPS, SETTLE = 500, 100       # 10 s at 50 Hz; the first 2 s are not scored
RECORD_ENV = 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="unitree_rl_mjlab checkout (holds the src/ tasks)")
    p.add_argument("--policy", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve()))

    import mujoco
    import onnxruntime as ort
    import torch
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = len(COMMANDS)
    for name in ("push_robot", "encoder_bias", "base_com", "foot_friction"):   # nominal robot, no pushes
        cfg.events.pop(name, None)
    twist = cfg.commands["twist"]
    twist.heading_command = False
    twist.ranges.heading = None
    twist.resampling_time_range = (1e9, 1e9)
    for field in ("rel_standing_envs", "rel_heading_envs", "rel_world_envs", "rel_forward_envs", "init_velocity_prob"):
        if hasattr(twist, field):
            setattr(twist, field, 0.0)

    env = ManagerBasedRlEnv(cfg=cfg, device="cpu" if not torch.cuda.is_available() else "cuda:0")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(env.sim.mj_model, str(out / "go2_flat.mjb"))

    session = ort.InferenceSession(a.policy, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch_one = session.get_inputs()[0].shape[0] == 1     # the export may fix the batch size to 1

    def policy(obs):
        if batch_one:
            return np.concatenate([session.run(None, {input_name: o[None]})[0] for o in obs])
        return session.run(None, {input_name: obs})[0]

    env.reset()
    term = env.command_manager.get_term("twist")
    command = torch.tensor(COMMANDS, dtype=torch.float32, device=env.device)

    def set_command():
        term.vel_command_b[:] = command
        if hasattr(term, "vel_command_w"):
            term.vel_command_w[:] = command

    set_command()
    obs = env.observation_manager.compute(update_history=True)["actor"].cpu().numpy().astype(np.float32)
    robot = env.scene["robot"]
    record = {k: [] for k in ("obs", "action", "qpos", "qvel", "command", "episode_step")}
    velocity = []
    fell = np.zeros(len(COMMANDS), bool)
    for _ in range(STEPS):
        action = policy(obs)
        record["obs"].append(obs[RECORD_ENV])
        record["action"].append(action[RECORD_ENV])
        record["qpos"].append(env.sim.data.qpos[RECORD_ENV].cpu().numpy().copy())
        record["qvel"].append(env.sim.data.qvel[RECORD_ENV].cpu().numpy().copy())
        record["command"].append(obs[RECORD_ENV][6:9])
        record["episode_step"].append(int(env.episode_length_buf[RECORD_ENV]))   # 0 again after a reset
        o, _, terminated, _, _ = env.step(torch.as_tensor(action, device=env.device))
        fell |= terminated.cpu().numpy()
        set_command()
        obs = env.observation_manager.compute(update_history=False)["actor"].cpu().numpy().astype(np.float32)
        lin = robot.data.root_link_lin_vel_b.cpu().numpy()
        ang = robot.data.root_link_ang_vel_b.cpu().numpy()
        velocity.append(np.stack([lin[:, 0], lin[:, 1], ang[:, 2]], 1))

    mean = np.stack(velocity)[SETTLE:].mean(0)
    rows = [{"command": list(c), "measured": [round(float(x), 3) for x in m], "fell": bool(f)}
            for c, m, f in zip(COMMANDS, mean, fell)]
    (out / "eval.json").write_text(json.dumps({"seconds": STEPS * env.step_dt, "settle_s": SETTLE * env.step_dt,
                                               "rows": rows}, indent=1))
    np.savez_compressed(out / "rollout.npz", **{k: np.stack(v) for k, v in record.items()})
    for r in rows:
        print(f"command {r['command']}  measured {r['measured']}  fell {r['fell']}")
    env.close()


if __name__ == "__main__":
    main()
