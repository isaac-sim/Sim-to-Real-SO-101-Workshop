"""Headless smoke test for the workshop tasks (no leader arm, no GUI needed).

Builds the env, steps it with zero actions, forces a reset every 40 steps so the
reset/randomization events run, and prints observation shapes plus final root poses
(quaternions are xyzw in Isaac Lab 3.x).

    python -m sim_to_real_so101.scripts.smoke_test --task Lerobot-So101-Teleop-Vials-To-Rack-DR --steps 240

Look for "SMOKE DONE" at the end; any exception exits non-zero.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True)
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import sim_to_real_so101.tasks  # noqa: E402,F401


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _shapes(o):
    if isinstance(o, dict):
        return {k: _shapes(v) for k, v in o.items()}
    return tuple(o.shape) if hasattr(o, "shape") else type(o).__name__


cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
env = gym.make(args.task, cfg=cfg)
print("SMOKE env created", flush=True)
obs, _ = env.reset()
print("SMOKE obs shapes:", _shapes(obs), flush=True)
scene = env.unwrapped.scene
with torch.inference_mode():
    for i in range(args.steps):
        env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
        if i % 40 == 39:
            env.reset()
            print(f"SMOKE step {i + 1} ok, forced reset", flush=True)
for name in scene.keys():
    ent = scene[name]
    if hasattr(ent, "data") and hasattr(ent.data, "root_pose_w"):
        print(f"SMOKE pose {name} (pos, xyzw): {_t(ent.data.root_pose_w)[0].cpu().numpy().round(3)}", flush=True)
print("SMOKE DONE", flush=True)
env.close()
app.close()
