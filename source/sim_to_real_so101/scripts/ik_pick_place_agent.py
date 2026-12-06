"""Scripted IK agent: pick the vials and place them upright in the rack.

Runs on the Vials-To-Rack tasks with privileged sim state (no leader arm needed):

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --viz kit
    python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --episodes 5

Look for "[PICKPLACE]" (controller) and "[RACK]" (the task's own success check) in the log.
See docs/ik-pick-place.md for how it works.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted IK pick-and-place agent for the vials-to-rack tasks.")
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Vials-To-Rack", help="Name of the task.")
parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run.")
parser.add_argument("--max_vials", type=int, default=None, help="Stop after placing this many vials (default: all).")
parser.add_argument("--max_steps", type=int, default=6000, help="Step budget per episode.")
parser.add_argument("--seed", type=int, default=101, help="Environment seed.")
parser.add_argument("--frames_dir", type=str, default=None, help="Save external-camera PNGs here (debugging).")
parser.add_argument("--frames_every", type=int, default=15, help="Save every N-th frame.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.vial_pick_place import VialPickPlaceController


def _save_frame(obs, path):
    from PIL import Image

    visual = obs.get("visual", {})
    key = next((k for k in ("rgb_external_D455", "rgb_ego") if k in visual), None)
    if key is None:
        return
    img = visual[key][0]
    img = img.torch if hasattr(img, "torch") else img
    Image.fromarray(img[..., :3].to(torch.uint8).cpu().numpy()).save(path)


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    if args_cli.frames_dir:
        os.makedirs(args_cli.frames_dir, exist_ok=True)

    results = []
    for episode in range(args_cli.episodes):
        # reset inside inference mode: the task's grasp/placement terms keep state tensors that were
        # created during env.step() (inference mode) and are updated in place on reset
        with torch.inference_mode():
            obs, _ = env.reset()
        ctrl = VialPickPlaceController(env, max_vials=args_cli.max_vials)
        print(f"[INFO]: episode {episode}", flush=True)
        for step in range(args_cli.max_steps):
            if not simulation_app.is_running():
                break
            with torch.inference_mode():
                action = ctrl.step()
                obs, _, terminated, truncated, _ = env.step(action)
            if args_cli.frames_dir and step % args_cli.frames_every == 0:
                _save_frame(obs, os.path.join(args_cli.frames_dir, f"ep{episode:02d}_{step:05d}.png"))
            if bool(terminated.any()) or bool(truncated.any()):
                print(f"[INFO]: episode ended by the env at step {step} (terminated={bool(terminated.any())})", flush=True)
                break
            if ctrl.done:
                break
        results.append((len(ctrl.placed), ctrl.placed, ctrl.failed, step))
        print(f"[INFO]: episode {episode}: placed {ctrl.placed}, failed {ctrl.failed}, steps {step}", flush=True)

    total = sum(r[0] for r in results)
    print(f"[INFO]: placed {total} vials over {len(results)} episode(s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
