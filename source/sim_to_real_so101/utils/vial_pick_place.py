"""Scripted IK pick-and-place of vials into the rack (Vials-To-Rack tasks).

The controller reads privileged sim state (vial, rack and gripper poses), plans with
:class:`SO101Kinematics`, and returns absolute joint-position actions for the
``JointPositionActionCfg`` the tasks use, so it can stand in for the leader arm.

Why it works the way it does (5-DOF arm):

* A rigid grasp keeps the angle between the gripper's approach axis and the vial axis.
  The vials lie on their side and must end up standing in a slot, so the only grasp that
  allows a cap-up insert with the gripper pointing down or sideways is a *straight-down*
  grasp. The insert is then done with the gripper horizontal.
* Straight-down grasps don't reach the far vials. Those are first picked with a tilted
  grasp, set down lying radially near the robot, and re-picked straight down (a regrasp).
* The sim arm sags under gravity (low P gains), so a slow integral term on the joint
  targets removes the steady-state error, and the insert is corrected using the vial's
  measured pose in the hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .so101_kinematics import AxisTarget, SO101Kinematics, pose_to_T

D = torch.float64
UP = torch.tensor([0.0, 0.0, 1.0], dtype=D)

# Vial geometry (Vial_opaque.usda, metres, vial root frame, +z towards the cap).
VIAL_BOTTOM_Z = -0.017
VIAL_CENTRE_Z = 0.041
VIAL_BODY_RADIUS = 0.0157
# Rack geometry (Vial_rack_simple.usda, rack root frame).
RACK_SIZE = 0.12
RACK_TOP_Z = 0.073

# Deepest modelled tool-vs-arm penetration (gripper + camera mount boxes vs base/shoulder/upper/fore-arm
# boxes, see SO101Kinematics.collision_residual) that still counts as collision-free. The IK keeps a 5 mm margin.
SELF_COLLISION_TOL = 0.001

JAW_OPEN = 0.40
JAW_WIDE = 0.55
JAW_CLOSED = -0.17

# Gripper-frame points on the underside of the gripper when it is horizontal with +y up
# (wrist-roll housing and jaw body). Used to keep the gripper above the rack while inserting.
GRIPPER_UNDERSIDE_Y = -0.028


@dataclass
class PickPlaceCfg:
    grasp_s: float = 0.062  # straight-down grasp point, distance from vial root towards the cap
    direct_grasp_s: tuple = (0.062, 0.052, 0.044)  # tried in order when picking without a regrasp
    fixed_finger_gap: float = 0.004  # aim the vial this far off the fixed finger, the jaw closes the gap
    hover_dz: float = 0.045  # pre-grasp height above the grasp point
    lift_z: float = 0.17  # TCP height after a straight-down grasp
    insert_hover: float = 0.02  # vial bottom height above the rack top before the insert
    insert_depth: float = 0.035  # vial bottom depth below the rack top when released
    rack_clearance: float = 0.006  # gripper underside above the rack top
    tilts_deg: tuple = (25.0, 35.0, 45.0, 15.0, 55.0)  # tilted-grasp approach angles, from vertical
    integral_gain: float = 0.04  # per step, joint-space sag compensation
    integral_limit: float = 0.15  # rad
    ik_iters_track: int = 12
    verbose: bool = True


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _T(pose7: torch.Tensor) -> torch.Tensor:
    return pose_to_T(pose7[None, :3].to(D), pose7[None, 3:7].to(D))[0]


class VialPickPlaceController:
    """Generator-driven state machine. Call :meth:`reset` after ``env.reset()``, then
    :meth:`step` once per ``env.step`` to get the next action (shape ``(1, 6)``)."""

    def __init__(self, env, vials=("vial_1", "vial_2", "vial_3"), rack="rack_left", cfg: PickPlaceCfg | None = None,
                 max_vials: int | None = None):
        import isaaclab.sim as sim_utils

        self.env = env.unwrapped
        self.cfg = cfg or PickPlaceCfg()
        self.vial_names = list(vials)
        self.rack_name = rack
        self.max_vials = max_vials
        self.robot = self.env.scene["robot"]
        self.device = self.env.device
        stage = sim_utils.get_current_stage()
        robot_path = sim_utils.find_matching_prims(self.robot.cfg.prim_path)[0].GetPath().pathString
        self.kin = SO101Kinematics.from_stage(stage, robot_path)
        self.gripper_idx = self.robot.body_names.index("gripper")
        self.slots_local = self._read_slots(stage)
        cm = self.kin.collision
        self._log("self-collision boxes (centre, size mm): tool " + ", ".join(
            f"{(c*1000).numpy().round(0).tolist()} {(2*h*1000).numpy().round(0).tolist()}" for c, h in cm.tool_boxes)
            + " | links " + ", ".join(f"#{i} {(2*h*1000).numpy().round(0).tolist()}" for i, c, h in cm.link_boxes))
        self.q_home = self._safe_home(self._t(self.robot.data.default_joint_pos)[0, :5].to(D).cpu())
        self.reset()

    def _safe_home(self, q_default):
        """The env's default pose, or the closest variant of it whose tool clears the arm."""
        base = self._base_T()
        d = float(self.kin.collision_depth(q_default[None], base)[0])
        if d < SELF_COLLISION_TOL:
            return q_default
        candidates = []
        for droll in (math.pi, math.pi / 2, -math.pi / 2):
            q = q_default.clone()
            q[4] = (q[4] + droll + math.pi) % (2 * math.pi) - math.pi
            candidates.append(q)
        for wrist in (1.2, 0.9, 0.6):
            q = q_default.clone()
            q[3] = wrist
            candidates.append(q)
        for q in candidates:
            q = torch.clamp(q, self.kin.q_lower, self.kin.q_upper)
            if float(self.kin.collision_depth(q[None], base)[0]) < SELF_COLLISION_TOL:
                self._log(f"default pose puts the tool {d*1000:.0f} mm into the arm; using home {q.numpy().round(2).tolist()}")
                return q
        self._log(f"default pose puts the tool {d*1000:.0f} mm into the arm and no nearby variant clears it")
        return q_default

    # ------------------------------------------------------------------ sim state helpers
    @staticmethod
    def _t(x):
        return x.torch if hasattr(x, "torch") else x

    def _read_slots(self, stage):
        """Slot centres (x, y) in the rack body frame, from the rack's ``top_*`` marker prims."""
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

        rack_path = sim_utils.find_matching_prims(self.env.scene[self.rack_name].cfg.prim_path)[0].GetPath()
        slots = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(rack_path)):
            if prim.GetName().startswith("top_"):
                M = UsdGeom.Xformable(prim).GetLocalTransformation()
                t = M.ExtractTranslation()
                slots.append((prim.GetName(), (t[0], t[1])))
        slots.sort()
        return torch.tensor([s[1] for s in slots], dtype=D)

    def _q(self) -> torch.Tensor:
        return self._t(self.robot.data.joint_pos)[0, :5].to(D).cpu()

    def _base_T(self) -> torch.Tensor:
        return _T(self._t(self.robot.data.root_pose_w)[0].cpu())[None]

    def _gripper_T(self) -> torch.Tensor:
        return _T(self._t(self.robot.data.body_pose_w)[0, self.gripper_idx].cpu())

    def _vial_T(self, name) -> torch.Tensor:
        return _T(self._t(self.env.scene[name].data.root_pose_w)[0].cpu())

    def _rack_T(self) -> torch.Tensor:
        return _T(self._t(self.env.scene[self.rack_name].data.root_pose_w)[0].cpu())

    def _slots_w(self) -> torch.Tensor:
        R = self._rack_T()
        local = torch.cat([self.slots_local, torch.zeros(len(self.slots_local), 1, dtype=D)], 1)
        return (R[:3, :3] @ local.T).T + R[:3, 3]

    def _rack_top_z(self) -> float:
        R = self._rack_T()
        return float(R[2, 3] + RACK_TOP_Z * R[2, 2])

    def _yaw_axis(self) -> torch.Tensor:
        _, axes, origins = self.kin.forward(self._q()[None], self._base_T())
        return origins[0, 0]

    def _in_rack(self, name) -> bool:
        V = self._vial_T(name)
        if V[2, 2].abs() < 0.9:
            return False
        R = self._rack_T()
        p = R[:3, :3].T @ (V[:3, 3] - R[:3, 3])
        return bool((p[0] > 0) & (p[0] < RACK_SIZE) & (p[1] > 0) & (p[1] < RACK_SIZE) & (p[2] < 0.1))

    def _log(self, msg):
        if self.cfg.verbose:
            print(f"[PICKPLACE] {msg}", flush=True)

    # ------------------------------------------------------------------ public API
    def reset(self):
        self.q_cmd = None
        self.jaw_cmd = JAW_CLOSED
        self.bias = torch.zeros(5, dtype=D)
        self.reserved_slots: set[int] = set()
        self.placed: list[str] = []
        self.failed: list[str] = []
        self.done = False
        self.max_self_penetration = 0.0
        self._steps = 0
        self._gen = self._run()

    def step(self) -> torch.Tensor:
        q_meas = self._q()
        if self.q_cmd is None:
            self.q_cmd = q_meas.clone()
        try:
            q_plan, jaw = next(self._gen)
            self.q_cmd, self.jaw_cmd = q_plan.clone(), jaw
        except StopIteration:
            self.done = True
        # integral sag compensation on the arm joints
        self.bias = (self.bias + self.cfg.integral_gain * (self.q_cmd - q_meas)).clamp(
            -self.cfg.integral_limit, self.cfg.integral_limit
        )
        # bookkeeping: deepest modelled tool-vs-arm penetration actually reached (measured joints)
        self._steps += 1
        if self._steps > 120:  # after the arm has left the env's reset pose
            depth = float(self.kin.collision_depth(q_meas[None], self._base_T())[0])
            self.max_self_penetration = max(self.max_self_penetration, depth)
        q_out = torch.clamp(self.q_cmd + self.bias, self.kin.q_lower, self.kin.q_upper)
        action = torch.zeros(1, 6, device=self.device)
        action[0, :5] = q_out.to(action.dtype).to(self.device)
        action[0, 5] = self.jaw_cmd
        return action

    # ------------------------------------------------------------------ IK helpers
    def _seeds(self, target_w: torch.Tensor) -> torch.Tensor:
        ya = self._yaw_axis()
        yaw = -math.atan2(float(target_w[1] - ya[1]), float(target_w[0] - ya[0]))
        shapes = [(0.0, 0.0, 1.0), (0.5, -0.3, 1.2), (0.9, 0.0, 0.0), (0.8, 0.2, -0.6), (0.3, 0.6, 0.4),
                  (1.1, -0.6, 0.6), (-0.3, 0.6, 1.2), (0.6, 0.6, -0.9)]
        rolls = [-1.57, 0.0, 1.57]
        seeds = [torch.tensor([yaw, a, b, c, r], dtype=D) for (a, b, c) in shapes for r in rolls]
        seeds.append(self.q_cmd if self.q_cmd is not None else self._q())
        return torch.stack(seeds)

    def _ik(self, point_g, target_w, axes, q_seed=None, iters=150, n_best_tol=(1.5e-3, 0.03), accept=None):
        """Multi-start IK. Returns (q, ok, pos_err, axis_err), preferring solutions near the
        current command. ``accept(G)`` can reject solutions by their gripper pose (N, 4, 4)."""
        seeds = self._seeds(target_w) if q_seed is None else q_seed[None].clone()
        N = seeds.shape[0]
        base = self._base_T().expand(N, 4, 4)
        r = self.kin.solve(seeds, base, point_g, target_w, axes, iters=iters)
        ok = (r.pos_err < n_best_tol[0]) & (r.axis_err < n_best_tol[1]) & (r.collision < SELF_COLLISION_TOL)
        if accept is not None:
            ok = ok & accept(self.kin.gripper_pose(r.q, base))
        ref = self.q_cmd if self.q_cmd is not None else self._q()
        score = r.pos_err * 10 + r.axis_err + 0.02 * (r.q - ref).abs().sum(1) + (~ok) * 100.0
        i = int(torch.argmin(score))
        return r.q[i], bool(ok[i]), float(r.pos_err[i]), float(r.axis_err[i])

    # ------------------------------------------------------------------ motion primitives (generators)
    def _hold(self, steps, jaw=None):
        q = self.q_cmd.clone()
        for _ in range(steps):
            yield q, (self.jaw_cmd if jaw is None else jaw)

    def _path_depth(self, q0, q1, n=24) -> float:
        """Deepest modelled self-penetration along the straight joint-space path q0 -> q1."""
        s = torch.linspace(0, 1, n, dtype=D)[:, None]
        qs = q0[None] + (q1 - q0)[None] * s
        return float(self.kin.collision_depth(qs, self._base_T().expand(n, 4, 4)).max())

    def _via_pose(self, q0, q1):
        """A raised, folded-out posture between q0 and q1 that keeps the tool clear of the arm."""
        best = None
        for pitch, elbow, wrist in [(0.0, 0.0, 0.0), (-0.3, 0.3, 0.3), (0.2, -0.2, 0.6), (0.0, 0.5, -0.3)]:
            for roll in (q1[4], q0[4]):
                via = torch.tensor([(q0[0] + q1[0]) / 2, pitch, elbow, wrist, float(roll)], dtype=D)
                d = max(self._path_depth(q0, via), self._path_depth(via, q1))
                if best is None or d < best[0]:
                    best = (d, via)
                if d < SELF_COLLISION_TOL:
                    return via, d
        return best[1], best[0]

    def _move_joints(self, q_goal, duration_s, jaw=None, jaw_goal=None):
        q0 = self.q_cmd.clone()
        j0 = self.jaw_cmd if jaw is None else jaw
        j1 = j0 if jaw_goal is None else jaw_goal
        waypoints = [q_goal]
        # a move may start in collision (e.g. the env's reset pose) as long as it doesn't go deeper
        start_depth = float(self.kin.collision_depth(q0[None], self._base_T())[0])
        if (q_goal - q0).abs().max() > 1e-6 and self._path_depth(q0, q_goal) > start_depth + SELF_COLLISION_TOL:
            via, d = self._via_pose(q0, q_goal)
            self._log(f"joint move would clip the arm, going via a raised pose (path clearance {'ok' if d < SELF_COLLISION_TOL else f'{d*1000:.1f} mm deep'})")
            waypoints = [via, q_goal]
        n = max(1, int(duration_s / self.env.step_dt / len(waypoints)))
        start = q0
        for k, wp in enumerate(waypoints):
            for i in range(1, n + 1):
                s = _smooth(i / n)
                frac = (k + i / n) / len(waypoints)
                yield start + (wp - start) * s, j0 + (j1 - j0) * frac
            start = wp

    def _move_cart(self, point_g, target_fn, axes_fn, duration_s, jaw=None):
        """Straight-line task-space move. target_fn(s)/axes_fn(s) give the target at s in [0, 1]."""
        n = max(1, int(duration_s / self.env.step_dt))
        q = self.q_cmd.clone()
        jaw = self.jaw_cmd if jaw is None else jaw
        for i in range(1, n + 1):
            s = _smooth(i / n)
            q, _, _, _ = self._ik(point_g, target_fn(s), axes_fn(s), q_seed=q, iters=self.cfg.ik_iters_track)
            yield q, jaw

    def _wait_settled(self, max_steps=90, tol=0.005):
        for i in range(max_steps):
            yield self.q_cmd.clone(), self.jaw_cmd
            if i > 10 and (self.q_cmd - self._q()).abs().max() < tol:
                return

    # ------------------------------------------------------------------ grasp geometry
    def _vial_axis(self, name):
        V = self._vial_T(name)
        return V[:3, 2], V[:3, 3]

    def _down_grasp(self, name, s):
        """Straight-down grasp: approach down, gripper +y along the vial axis towards the cap."""
        v, root = self._vial_axis(name)
        v_h = _unit(torch.tensor([v[0], v[1], 0.0], dtype=D))
        x_g = _unit(torch.linalg.cross(v_h, UP))  # jaw closing direction
        target = root + v * s - x_g * self.cfg.fixed_finger_gap
        axes = [AxisTarget(torch.tensor([0, 0, 1.0], dtype=D), UP, 0.3), AxisTarget(torch.tensor([0, 1.0, 0], dtype=D), v_h, 0.3)]
        return target, axes

    def _tilted_grasp(self, name, tilt, sign):
        """Tilted grasp at the vial centre: approach tilted ``tilt`` from vertical (the arm's
        geometry puts it in its own plane), jaws across the vial, opening towards ``sign``."""
        v, root = self._vial_axis(name)
        c = root + v * VIAL_CENTRE_Z
        ya = self._yaw_axis()
        rad = _unit(torch.tensor([c[0] - ya[0], c[1] - ya[1], 0.0], dtype=D))
        a = -math.cos(tilt) * UP + math.sin(tilt) * rad  # approximate approach, for the targets
        x_g = _unit(torch.linalg.cross(a, v)) * sign  # approximate jaw-opening direction
        target = c - x_g * self.cfg.fixed_finger_gap
        axes = [
            AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), UP, 0.3, dot=-math.cos(tilt)),
            AxisTarget(torch.tensor([1.0, 0, 0], dtype=D), v, 0.3, dot=0.0),
        ]
        accept = lambda G: (G[:, :3, 0] @ x_g) > 0.5  # noqa: E731
        return target, axes, a, x_g, accept

    def _neighbour_side(self, name, x_g):
        """Distance from the jaw-side of the vial to the nearest other vial (bigger is better)."""
        _, root = self._vial_axis(name)
        best = 1.0
        for other in self.vial_names:
            if other == name:
                continue
            V = self._vial_T(other)
            d = V[:3, 3] + V[:3, 2] * VIAL_CENTRE_Z - (root)
            if float(d @ x_g) > 0:
                best = min(best, float(d[:2].norm()))
        return best

    # ------------------------------------------------------------------ high-level steps
    def _run(self):
        yield from self._hold(30)
        while True:
            if self.max_vials is not None and len(self.placed) >= self.max_vials:
                break
            todo = [n for n in self.vial_names if n not in self.placed and n not in self.failed and not self._in_rack(n)]
            slot = self._choose_slot()
            if not todo or slot is None:
                break
            name = self._choose_vial(todo)
            self._log(f"next: {name} -> slot {slot}")
            ok = yield from self._transfer(name, slot)
            if ok:
                self.placed.append(name)
            else:
                self.failed.append(name)
        self._log(f"finished: placed={self.placed} failed={self.failed}, "
                  f"deepest tool-into-arm penetration (model) {self.max_self_penetration*1000:.1f} mm")
        yield from self._move_joints(self.q_home, 1.5, jaw_goal=JAW_CLOSED)
        yield from self._hold(30)

    def _choose_slot(self):
        slots = self._slots_w()
        occupied = set(self.reserved_slots)
        for n in self.vial_names:
            V = self._vial_T(n)
            d = (slots[:, :2] - V[:3, 3][:2]).norm(dim=1)
            if V[2, 2].abs() > 0.9 and d.min() < 0.03:
                occupied.add(int(d.argmin()))
        free = [i for i in range(len(slots)) if i not in occupied]
        if not free:
            return None
        ya = self._yaw_axis()
        return max(free, key=lambda i: float((slots[i, :2] - ya[:2]).norm()))  # far row first

    def _choose_vial(self, todo):
        # vials that can be picked straight down first, then the closest one
        ya = self._yaw_axis()

        def key(n):
            _, root = self._vial_axis(n)
            return (self._reachable_down_s(n) is None, float((root[:2] - ya[:2]).norm()))
        return min(todo, key=key)

    def _reachable_down_s(self, name):
        """Largest straight-down grasp point (towards the cap) that the arm reaches, or None."""
        for s in self.cfg.direct_grasp_s:
            target, axes = self._down_grasp(name, s)
            _, ok_hover, _, _ = self._ik(self.kin.tcp_g, target + UP * self.cfg.hover_dz, axes)
            if not ok_hover:
                continue
            _, ok_grasp, _, _ = self._ik(self.kin.tcp_g, target, axes)
            if ok_grasp:
                return s
        return None

    def _transfer(self, name, slot):
        # 1) straight-down grasp, directly or via a regrasp
        s = self._reachable_down_s(name)
        if s is None:
            self._log(f"{name}: straight-down grasp out of reach, regrasping")
            ok = yield from self._regrasp(name)
            if not ok:
                return False
            s = self.cfg.grasp_s
        ok = yield from self._pick_down(name, s)
        if not ok:
            return False
        # 2) rotate upright and insert
        ok = yield from self._insert(name, slot)
        return ok

    def _pick_down(self, name, s, attempts=2):
        for attempt in range(attempts):
            target, axes = self._down_grasp(name, s)
            q_hover, ok, pe, ae = self._ik(self.kin.tcp_g, target + UP * self.cfg.hover_dz, axes)
            if not ok:
                self._log(f"{name}: no IK for the pre-grasp pose ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
                return False
            yield from self._move_joints(self.q_cmd, 0.3, jaw_goal=JAW_OPEN)
            yield from self._move_joints(q_hover, 1.5)
            yield from self._wait_settled()
            target, axes = self._down_grasp(name, s)  # re-read in case the vial moved
            start = target + UP * self.cfg.hover_dz
            yield from self._move_cart(self.kin.tcp_g, lambda s: start + (target - start) * s, lambda s: axes, 1.0)
            yield from self._wait_settled(45)
            yield from self._move_joints(self.q_cmd, 0.5, jaw_goal=JAW_CLOSED)
            yield from self._hold(10)
            # lift straight up
            G = self._gripper_T()
            p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
            p1 = p0.clone()
            p1[2] = self.cfg.lift_z
            yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: axes, 1.0)
            yield from self._hold(10)
            if self._is_held(name):
                self._log(f"{name}: grasped straight down at s={s*1000:.0f} mm")
                return True
            self._log(f"{name}: grasp failed (attempt {attempt + 1})")
        return False

    def _is_held(self, name):
        G = self._gripper_T()
        tcp = G[:3, :3] @ self.kin.tcp_g + G[:3, 3]
        V = self._vial_T(name)
        # distance from the TCP to the vial axis segment
        a, b = V[:3, 3] + V[:3, 2] * VIAL_BOTTOM_Z, V[:3, 3] + V[:3, 2] * 0.0995
        t = torch.clamp(((tcp - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return bool((tcp - (a + t * (b - a))).norm() < 0.03 and V[2, 3] > 0.07)

    def _regrasp(self, name):
        """Tilted pick, then put the vial down lying radially near the robot, cap outwards."""
        # choose tilt and jaw side
        best = None
        for tilt_deg in self.cfg.tilts_deg:
            for sign in (1.0, -1.0):
                target, axes, a, x_g, accept = self._tilted_grasp(name, math.radians(tilt_deg), sign)
                q_h, ok_h, _, _ = self._ik(self.kin.tcp_g, target - a * self.cfg.hover_dz, axes, accept=accept)
                if not ok_h:
                    continue
                q_g, ok_g, pe, ae = self._ik(self.kin.tcp_g, target, axes, accept=accept)
                if not ok_g:
                    continue
                score = -self._neighbour_side(name, x_g)
                if best is None or score < best[0] - 1e-3:
                    best = (score, tilt_deg, sign, q_h)
            if best is not None:
                break
        if best is None:
            self._log(f"{name}: no tilted grasp found")
            return False
        _, tilt_deg, sign, q_h = best
        self._log(f"{name}: tilted grasp at {tilt_deg:.0f} deg")
        yield from self._move_joints(self.q_cmd, 0.3, jaw_goal=JAW_OPEN)
        yield from self._move_joints(q_h, 1.5)
        yield from self._wait_settled()
        target, axes, a, x_g, _ = self._tilted_grasp(name, math.radians(tilt_deg), sign)
        start = target - a * self.cfg.hover_dz
        yield from self._move_cart(self.kin.tcp_g, lambda s: start + (target - start) * s, lambda s: axes, 1.0)
        yield from self._wait_settled(45)
        yield from self._move_joints(self.q_cmd, 0.5, jaw_goal=JAW_CLOSED)
        yield from self._hold(10)
        G = self._gripper_T()
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 + UP * 0.06
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: axes, 0.8)
        yield from self._hold(10)
        if not self._is_held(name):
            self._log(f"{name}: tilted grasp failed")
            return False

        # put it down at a free spot, lying radially, cap outwards
        H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
        centre_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_CENTRE_Z], dtype=D) + H[:3, 3]
        axis_g = H[:3, 2]
        spot = self._choose_spot(name, centre_g, axis_g)
        if spot is None:
            self._log(f"{name}: no free regrasp spot")
            return False
        spot_xy, rad = spot
        down_z = 0.0505 + 0.003
        put = torch.tensor([spot_xy[0], spot_xy[1], down_z], dtype=D)
        put_axes = [AxisTarget(axis_g, rad, 0.3)]
        q_above, _, _, _ = self._ik(centre_g, put + UP * 0.06, put_axes)
        yield from self._move_joints(q_above, 1.5)
        yield from self._wait_settled()
        above = put + UP * 0.06
        yield from self._move_cart(centre_g, lambda s: above + (put - above) * s, lambda s: put_axes, 0.8)
        yield from self._wait_settled(30)
        yield from self._move_joints(self.q_cmd, 0.4, jaw_goal=JAW_WIDE)
        yield from self._hold(15)
        # back off along the approach, then up
        G = self._gripper_T()
        app = -G[:3, 2]
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 - app * 0.05 + UP * 0.03
        cur_axes = [AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), app, 0.15)]
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: cur_axes, 0.7)
        yield from self._hold(20)
        v, _ = self._vial_axis(name)
        self._log(f"{name}: set down for regrasp at ({spot_xy[0]:.3f}, {spot_xy[1]:.3f}), axis z={float(v[2]):+.2f}")
        return abs(float(v[2])) < 0.3

    def _choose_spot(self, name, centre_g, axis_g):
        ya = self._yaw_axis()
        R = self._rack_T()
        others = [n for n in self.vial_names if n != name]
        candidates = []
        for x in (0.08, 0.10, 0.12, 0.14):
            for y in (-0.13, -0.10, -0.07, -0.04, -0.01, 0.02, 0.05):
                c = torch.tensor([x, y, 0.0505], dtype=D)
                rad = _unit(torch.tensor([x - ya[0], y - ya[1], 0.0], dtype=D))
                pts = torch.stack([c + rad * t for t in torch.linspace(-0.06, 0.06, 9, dtype=D)])
                clear = 1.0
                for o in others:
                    V = self._vial_T(o)
                    opts = torch.stack([V[:3, 3] + V[:3, 2] * t for t in torch.linspace(VIAL_BOTTOM_Z, 0.0995, 9, dtype=D)])
                    clear = min(clear, float(torch.cdist(pts[:, :2], opts[:, :2]).min()))
                loc = (R[:3, :3].T @ (pts - R[:3, 3]).T).T
                dq = (loc[:, :2] - RACK_SIZE / 2).abs() - RACK_SIZE / 2
                clear = min(clear, float(dq.clamp_min(0).norm(dim=1).min()))
                if clear >= 0.05:
                    candidates.append((min(clear, 0.08), -float(c[:2].norm()), c, rad))
        # most clearance first (capped, then closest to the robot); take the first reachable one
        candidates.sort(key=lambda e: (e[0], e[1]), reverse=True)
        for _, _, c, rad in candidates:
            # both the put-down and the straight-down regrasp must be reachable
            _, ok1, _, _ = self._ik(centre_g, c + UP * 0.003, [AxisTarget(axis_g, rad, 0.3)])
            if not ok1:
                continue
            root = c - rad * VIAL_CENTRE_Z
            x_g = _unit(torch.linalg.cross(rad, UP))
            tgt = root + rad * self.cfg.grasp_s - x_g * self.cfg.fixed_finger_gap
            down_axes = [AxisTarget(torch.tensor([0, 0, 1.0], dtype=D), UP, 0.3), AxisTarget(torch.tensor([0, 1.0, 0], dtype=D), rad, 0.3)]
            _, ok2, _, _ = self._ik(self.kin.tcp_g, tgt, down_axes)
            if ok2:
                return (float(c[0]), float(c[1])), rad
        return None

    def _insert(self, name, slot):
        self.reserved_slots.add(slot)
        H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
        bottom_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + H[:3, 3]
        axis_g = H[:3, 2]
        slot_w = self._slots_w()[slot]
        top = self._rack_top_z()
        up_axes = [AxisTarget(axis_g, UP, 0.3)]
        hover = torch.tensor([slot_w[0], slot_w[1], top + self.cfg.insert_hover + 0.03], dtype=D)
        q_hover, ok, pe, ae = self._ik(bottom_g, hover, up_axes)
        if not ok:
            self._log(f"{name}: no IK above slot {slot} ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
            self.reserved_slots.discard(slot)
            return False
        # how deep can we go before the gripper underside reaches the rack top?
        tcp_above_bottom = float((self.kin.tcp_g - bottom_g) @ axis_g)
        depth_limit = tcp_above_bottom + GRIPPER_UNDERSIDE_Y - self.cfg.rack_clearance  # tcp_g y is 0
        depth = min(self.cfg.insert_depth, depth_limit)
        self._log(f"{name}: rotating upright, insert into slot {slot} at depth {depth*1000:.0f} mm")
        # rotate upright where we are (away from the rack), then carry it over the slot
        G = self._gripper_T()
        tcp = G[:3, :3] @ self.kin.tcp_g + G[:3, 3]
        upright = torch.tensor([tcp[0], tcp[1], hover[2]], dtype=D)
        q_up, ok_up, _, _ = self._ik(bottom_g, upright, up_axes)
        if ok_up:
            yield from self._move_joints(q_up, 1.5)
        yield from self._move_joints(q_hover, 1.5)
        yield from self._wait_settled(60, tol=0.003)

        # closed-loop alignment on the measured vial pose, then descend
        target = hover.clone()
        target[2] = top + self.cfg.insert_hover
        corr = torch.zeros(3, dtype=D)
        for it in range(5):
            # refresh the in-hand transform (the vial may have shifted in the fingers)
            H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
            bottom_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + H[:3, 3]
            axis_g = H[:3, 2]
            up_axes = [AxisTarget(axis_g, UP, 0.3)]
            q_t, _, _, _ = self._ik(bottom_g, target + corr, up_axes, q_seed=self.q_cmd, iters=60)
            yield from self._move_joints(q_t, 0.4)
            yield from self._wait_settled(60, tol=0.002)
            V = self._vial_T(name)
            b = V[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + V[:3, 3]
            err = target - b
            err[2] = 0.0
            tilt = math.degrees(math.acos(min(1.0, float(V[2, 2]))))
            self._log(f"{name}: align {it}: xy error {float(err.norm())*1000:.1f} mm, tilt {tilt:.1f} deg")
            if err.norm() < 0.0007:
                break
            corr = corr + err
        start = target + corr
        end = start.clone()
        end[2] = top - depth
        yield from self._move_cart(bottom_g, lambda s: start + (end - start) * s, lambda s: up_axes, 1.2)
        yield from self._wait_settled(30)
        yield from self._move_joints(self.q_cmd, 0.4, jaw_goal=JAW_OPEN)
        yield from self._hold(20)
        # back the gripper out horizontally, then up
        G = self._gripper_T()
        app = -G[:3, 2]
        app_h = _unit(torch.tensor([app[0], app[1], 0.0], dtype=D))
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 - app_h * 0.05
        p2 = p1 + UP * 0.05
        keep = [AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), app, 0.15)]
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: keep, 0.7)
        yield from self._move_cart(self.kin.tcp_g, lambda s: p1 + (p2 - p1) * s, lambda s: keep, 0.5)
        yield from self._hold(30)
        placed = self._in_rack(name)
        self._log(f"{name}: {'placed' if placed else 'NOT placed'} in slot {slot}")
        if not placed:
            self.reserved_slots.discard(slot)
        return placed
