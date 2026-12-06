# Scripted IK pick-and-place (vials to rack)

A scripted agent that picks the vials off the table and stands them upright in the rack, using
inverse kinematics on privileged sim state. It needs no leader arm. It is useful as a baseline, for checking
that a task is solvable, and as a starting point for generating demonstrations.

```bash
# inside the sim container; add --viz kit for a window
python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack
python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --episodes 5 --max_vials 1
```

The controller logs each stage with `[PICKPLACE]`. The task's own success check prints
`[RACK] vial_N placed in rack` when a vial counts as placed.
`--frames_dir DIR` saves external-camera PNGs for debugging.

| File | What it does |
|---|---|
| [utils/so101_kinematics.py](../source/sim_to_real_so101/utils/so101_kinematics.py) | FK for the 5 arm joints, read from the robot USD's joint frames, and a batched Levenberg-Marquardt IK. Pure torch. |
| [utils/vial_pick_place.py](../source/sim_to_real_so101/utils/vial_pick_place.py) | The pick-and-place state machine (`VialPickPlaceController`). Returns absolute joint targets for the task's action term. |
| [scripts/ik_pick_place_agent.py](../source/sim_to_real_so101/scripts/ik_pick_place_agent.py) | Runs the controller on a task for N episodes. |

## Why it can't just "grab and drop it in"

The SO-101 has 5 arm joints, so the IK can't reach an arbitrary 6-D gripper pose. The gripper's
approach axis always lies in the vertical plane of the arm, and the jaw rolls about it.

1. **A rigid grasp fixes the angle between the approach axis and the vial axis.** A vial lying on
   the table ends up standing in a slot. If the gripper is to point down or sideways at the insert (not up,
   with the wrist under the vial), that angle must be 90° at the pick. In other words, the pick must be
   **straight down**, with the jaws closing across the vial and the gripper's +y axis towards the cap. Then
   pitching the wrist 90° stands the vial up cap-first, with the gripper horizontal and its camera
   mount on top, clear of the rack.
2. **Straight-down grasps don't reach the far vials.** With the wrist 15 cm above the fingertips, the arm
   runs out of reach at about 0.25 m from the base at table height. The vials start 0.25–0.34 m out.
   Tilted grasps do reach them.
3. **So far vials are regrasped.** The agent picks the vial with a tilted grasp and sets it down lying
   radially, cap outwards, at a free spot near the base. Every spot within ~0.2 m was reachable straight
   down. Then it re-picks the vial straight down.

The insert itself is reachable everywhere in the rack's randomization range with the gripper horizontal.

## How a vial is moved

1. **Pick.** If `IK(straight-down grasp)` converges for the vial (grasp points 62, 52 or 44 mm from the
   vial root towards the cap are tried in order), it picks directly. Otherwise it regrasps as above.
   The regrasp spot is the reachable candidate with the most clearance from the other vials and the rack.
2. **Rotate upright.** After lifting, the vial is turned upright where it is, away from the rack. Then it is
   carried over the target slot. Slots in the far row (from the base) are filled first, because the
   gripper body trails behind the vial and would hit vials already standing in the near row.
3. **Align and insert.** The slot holes leave about 2 mm of radial clearance around the vial body (hole
   radius 17.8 mm at the rim, vial body 15.7 mm). Hovering 2 cm above the rim, the controller re-reads the
   vial's pose *in the hand* and corrects the target until the vial bottom is within 0.7 mm of the slot
   axis (usually one iteration). It then lowers the vial 35 mm into the hole, as deep as the gripper's
   underside allows (computed from the grasp point), opens the jaw, and backs out horizontally. The vial
   drops the rest of the way.

IK targets are expressed in terms of what matters for each stage:

- **Pick:** TCP position plus the approach and jaw axes.
- **Tilted pick:** TCP position plus scalar constraints. These are "approach is β from vertical" and "jaws
  across the vial" (`AxisTarget(..., dot=...)`), because the full direction is slightly inconsistent with
  the arm's offset plane.
- **Insert:** vial-bottom position plus "vial axis up", with the vial's pose in the gripper measured after
  the grasp. Rotation about the vial axis is left free.

## Self-collision (camera mount vs the arm)

The robot is simulated with self-collisions off (`enabled_self_collisions=False`), so PhysX lets the gripper and its
camera mount pass straight through the base, shoulder and arm. The hexnut mount is big enough to do that when the
arm folds near the base, for example when setting a vial down for the regrasp. The IK avoids it instead of the physics:

- **Collision model.** `SO101Kinematics.from_stage` builds a `CollisionModel` of bounding boxes, read from the
  robot USD in each body's frame:
  - **Tool:** the gripper's colliders, and the camera mount's visuals (the camera itself has no collider).
  - **Arm:** the base, shoulder, upper arm and forearm colliders.
  - **Excluded:** the wrist link, because the mount is bolted next to it.
- **In every IK solve.** Penetration between those boxes, inflated by a 5 mm margin, is an extra residual. Its
  Jacobian is taken by finite differences. A solution only counts as reachable if it is collision-free, so regrasp
  spots and grasps that would fold the camera into the arm are rejected.
- **Along joint-space moves.** The straight path between two IK solutions is checked. If it would clip the arm,
  the move goes through a raised, folded-out posture. The log says
  `joint move would clip the arm, going via a raised pose`.
- **At the end.** The episode summary reports the deepest modelled tool-into-arm penetration actually reached. On
  NoWalls-DR it was 1.8–2.1 mm into the (larger-than-the-part) bounding boxes.

## Things that bit

| Symptom | Cause | Fix |
|---|---|---|
| Gripper ends up ~1 cm low/short of the IK target, more when stretched out | The sim's joint P-gains are low (Pitch stiffness 30), so the arm sags under gravity. FK itself matches the sim to 0.1 mm. | Slow integral term on the joint targets (`integral_gain`, clamped to ±0.15 rad), plus the measured-pose alignment before the insert. |
| IK says the far vials are out of reach for *every* grasp | The default seed postures had the shoulder (`Pitch`) leaning back. For forward reach it's positive. | Multi-start IK with a yaw seed from the target bearing and postures on both branches. |
| Tilted grasps never "converge" (1.5–2 mm residual) | Asking for an exact approach direction plus jaw direction is 6 constraints for 5 joints, and the TCP is offset from the arm plane. | Constrain only the tilt and "jaws across the vial" (scalar dot constraints). |
| Rack slot poses from `UsdFrameView(...top_*).get_world_poses()` are stale (z = 0.16) | The rack is a physics body, and USD isn't updated from the sim. | Use the rack's `root_pose_w` and the slots' *local* transforms. |
| `RuntimeError: Inplace update to inference tensor outside InferenceMode` on the second `env.reset()` | The task's `any_vial_grasped`/`vial_placed_on_rack` terms keep state tensors created during `env.step()` inside `torch.inference_mode()`. | Call `env.reset()` inside `torch.inference_mode()` too, as `lerobot_agent.py` does. |

## Test results

Isaac Lab 3.0 container, headless, with cameras on:

| Task | Episodes | Vials moved | Failures |
|---|---|---|---|
| `Lerobot-So101-Teleop-Vials-To-Rack` (seeds 101 and 7) | 7 | 18 | 0 |
| `Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR` (hexnut camera mount) | 1 | 2 | 0 |

- Every vial needed the regrasp at the default reset ranges.
- Insert alignment was within 0.4 mm on the first try.
- When a vial was already standing in the rack at reset, the jaw sometimes brushed it while inserting into the
  neighbouring slot. That re-triggers the task's `[RACK]` message for it. The vial stays in its slot.

## Limits

- **Privileged state.** The controller reads vial, rack and gripper poses from the sim. Moving it to the
  real robot would need a pose estimate for the vials and the rack.
- **One env.** `num_envs = 1`, like the teleop scripts.
- **Slow.** It takes roughly 25–30 s of sim time per vial with a regrasp, because the moves are deliberately
  slow. The `*-Eval` tasks time out after 7.5 s, so use the non-eval tasks.
- **No dataset recording yet.** The actions are sim joint radians. `LeRobotSO101Interface.get_raw_actions_from_radians`
  converts them to the leader-arm units the recorder stores, so hooking up `LeRobotRecorder` is the next step.
