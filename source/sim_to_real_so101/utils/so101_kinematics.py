"""Forward and inverse kinematics for the SO-101 arm (5 arm joints + jaw).

Pure torch, no Isaac Sim imports, so it can be used offline and inside the sim loop.

The chain is the PhysX joint chain of the SO-101 USD: every joint is revolute about the
z axis of its joint frame, and each child body frame coincides with its joint frame
(``localPos1 = 0``, ``localRot1 = identity``), so

    T_child = T_parent @ T(localPos0, localRot0) @ Rz(q)

The default joint frames below were read from ``SO-ARM101-USD.usd``. Use
:meth:`SO101Kinematics.from_stage` to read them from a live stage instead (for other
robot USD variants).

Conventions: positions in metres, quaternions xyzw (Isaac Lab 3.x), angles in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]

# (localPos0 in parent body frame, localRot0 as xyzw quaternion), from the robot USD.
_DEFAULT_JOINT_FRAMES = {
    "Rotation": ((0.020790899, -0.0230745, 0.0948817), (0.70710552, 0.70710808, -8.963e-07, -8.963e-07)),
    "Pitch": ((-0.0303992, -0.0182778, -0.0542000), (0.5, 0.5, 0.50000179, -0.49999818)),
    "Elbow": ((-0.11257002, -0.0280000, 0.0), (3.84e-08, -3.0e-09, 0.70710802, 0.70710558)),
    "Wrist_Pitch": ((-0.13490003, 0.0051999, 0.0), (1.054e-07, 4.92e-08, 0.70710802, -0.70710552)),
    "Wrist_Roll": ((0.0, -0.0611000, 0.0181000), (1.0295e-06, 0.70710808, 0.70710546, 6.15e-07)),
}

# Tool centre point in the gripper body frame: between the fingertips, ~1.5 cm up from the
# fixed fingertip (which is at z = -0.104). The jaw closes along +x towards the fixed finger,
# whose inner face is at x = -0.008, so a 15.7 mm radius vial pressed against it is centred
# near x = +0.008. Fingers point along -z.
DEFAULT_TCP = (0.008, 0.0, -0.089)


def quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def matrix_to_quat_xyzw(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) to xyzw quaternion (w >= 0)."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    qw = 0.5 * torch.sqrt(torch.clamp(1 + t, min=1e-12))
    qx = 0.5 * torch.sqrt(torch.clamp(1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], min=0))
    qy = 0.5 * torch.sqrt(torch.clamp(1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], min=0))
    qz = 0.5 * torch.sqrt(torch.clamp(1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], min=0))
    qx = torch.copysign(qx, m[..., 2, 1] - m[..., 1, 2])
    qy = torch.copysign(qy, m[..., 0, 2] - m[..., 2, 0])
    qz = torch.copysign(qz, m[..., 1, 0] - m[..., 0, 1])
    q = torch.stack([qx, qy, qz, qw], dim=-1)
    return q / q.norm(dim=-1, keepdim=True)


def _homog(R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    T = torch.zeros(R.shape[:-2] + (4, 4), dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def _rot_z(q: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(q), torch.sin(q)
    o, z = torch.ones_like(q), torch.zeros_like(q)
    R = torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(q.shape + (3, 3))
    return _homog(R, torch.zeros(q.shape + (3,), dtype=q.dtype, device=q.device))


@dataclass
class AxisTarget:
    """Make a gripper-fixed unit vector ``axis_g`` point along world direction ``dir_w``
    (two constraints), or, if ``dot`` is given, only make ``axis_g . dir_w == dot``
    (one constraint, e.g. "jaws across the vial" or "approach tilted 30 deg from vertical")."""

    axis_g: torch.Tensor  # (3,) or (N, 3), in the gripper body frame
    dir_w: torch.Tensor  # (3,) or (N, 3), world frame
    weight: float = 0.3  # metres of position error that count as much as 1.0 of axis error
    dot: float | None = None


def _box_points(center: torch.Tensor, half: torch.Tensor, n: int = 3) -> torch.Tensor:
    """n x n x n grid of points spanning a box (surface and inside)."""
    g = torch.linspace(-1.0, 1.0, n, dtype=center.dtype)
    grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return center + grid * half


def _box_sdf(p: torch.Tensor, center: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (..., 3) to an axis-aligned box (negative inside)."""
    d = (p - center).abs() - half
    return d.clamp_min(0).norm(dim=-1) + d.max(dim=-1).values.clamp_max(0)


@dataclass
class CollisionModel:
    """Boxes for self-collision checks between the tool (gripper + camera mount) and the arm.

    ``link_boxes``: (frame index, centre, half extents) in that link's frame, where frame -1 is the
    base and 0..3 are shoulder, upper_arm, lower_arm, wrist. ``tool_boxes``: (centre, half extents) in
    the gripper frame. Pairs are checked both ways by sampling a grid of points in each box."""

    link_boxes: list
    tool_boxes: list
    margin: float = 0.005

    def __post_init__(self):
        self.tool_pts = torch.cat([_box_points(c, h) for c, h in self.tool_boxes])  # (P, 3) gripper frame


@dataclass
class IKResult:
    q: torch.Tensor  # (N, 5) arm joint positions
    pos_err: torch.Tensor  # (N,) metres
    axis_err: torch.Tensor  # (N,) radians, worst axis
    converged: torch.Tensor  # (N,) bool
    collision: torch.Tensor | None = None  # (N,) deepest modelled self-penetration, metres


@dataclass
class SO101Kinematics:
    joint_pos0: torch.Tensor = field(default=None)  # (5, 3)
    joint_rot0: torch.Tensor = field(default=None)  # (5, 3, 3)
    q_lower: torch.Tensor = field(default=None)  # (5,)
    q_upper: torch.Tensor = field(default=None)  # (5,)
    tcp_g: torch.Tensor = field(default=None)  # (3,)
    collision: CollisionModel | None = None
    dtype: torch.dtype = torch.float64
    device: str = "cpu"

    def __post_init__(self):
        kw = dict(dtype=self.dtype, device=self.device)
        if self.joint_pos0 is None:
            self.joint_pos0 = torch.tensor([_DEFAULT_JOINT_FRAMES[j][0] for j in ARM_JOINTS], **kw)
            self.joint_rot0 = quat_xyzw_to_matrix(
                torch.tensor([_DEFAULT_JOINT_FRAMES[j][1] for j in ARM_JOINTS], **kw)
            )
        if self.q_lower is None:
            self.q_lower = torch.tensor([-1.9199, -1.7453, -1.7453, -1.6581, -2.7925], **kw)
            self.q_upper = torch.tensor([1.9199, 1.7453, 1.5708, 1.6581, 2.7925], **kw)
        if self.tcp_g is None:
            self.tcp_g = torch.tensor(DEFAULT_TCP, **kw)
        self._T0 = _homog(self.joint_rot0, self.joint_pos0)  # (5, 4, 4)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_stage(cls, stage, robot_prim_path: str, **kwargs) -> "SO101Kinematics":
        """Read the arm's joint frames and limits from a USD stage (any SO-101 variant)."""
        from pxr import Usd, UsdPhysics

        pos, quat, lo, hi = [], [], [], []
        joints = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joints[prim.GetName()] = UsdPhysics.RevoluteJoint(prim)
        for name in ARM_JOINTS:
            j = joints[name]
            if j.GetAxisAttr().Get() != "Z":
                raise ValueError(f"{name}: expected a z-axis revolute joint")
            p = j.GetLocalPos0Attr().Get()
            r = j.GetLocalRot0Attr().Get()
            pos.append(tuple(p))
            quat.append((*r.GetImaginary(), r.GetReal()))
            lo.append(math.radians(j.GetLowerLimitAttr().Get()))
            hi.append(math.radians(j.GetUpperLimitAttr().Get()))
        kw = dict(dtype=kwargs.get("dtype", torch.float64), device=kwargs.get("device", "cpu"))
        if "collision" not in kwargs:
            kwargs["collision"] = cls._collision_from_stage(stage, robot_prim_path, kw["dtype"])
        return cls(
            joint_pos0=torch.tensor(pos, **kw),
            joint_rot0=quat_xyzw_to_matrix(torch.tensor(quat, **kw)),
            q_lower=torch.tensor(lo, **kw),
            q_upper=torch.tensor(hi, **kw),
            **kwargs,
        )

    @staticmethod
    def _collision_from_stage(stage, robot_prim_path: str, dtype) -> CollisionModel:
        """Bounding boxes of the arm links' colliders, and of the gripper + its camera mount (visuals,
        since the mount may have no collider of its own), each in its body frame."""
        from pxr import Usd, UsdGeom

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide])

        def box(path, body):
            prim, bprim = stage.GetPrimAtPath(path), stage.GetPrimAtPath(f"{robot_prim_path}/{body}")
            if not prim.IsValid() or not prim.IsActive():
                return None
            r = cache.ComputeRelativeBound(prim, bprim).ComputeAlignedRange()
            if r.IsEmpty():
                return None
            lo, hi = torch.tensor(list(r.GetMin()), dtype=dtype), torch.tensor(list(r.GetMax()), dtype=dtype)
            return (hi + lo) / 2, (hi - lo) / 2

        links = []
        for i, body in [(-1, "base"), (0, "shoulder"), (1, "upper_arm"), (2, "lower_arm")]:
            b = box(f"{robot_prim_path}/{body}/collisions", body)
            if b is not None:
                links.append((i, *b))
        tools = []
        gripper = f"{robot_prim_path}/gripper"
        for path in [f"{gripper}/collisions", f"{gripper}/visuals/hexnut_camera_mount", f"{gripper}/visuals/camera_mount"]:
            b = box(path, "gripper")
            if b is not None:
                tools.append(b)
        return CollisionModel(link_boxes=links, tool_boxes=tools)

    # ------------------------------------------------------------------ self-collision
    def collision_residual(self, q: torch.Tensor, base_T: torch.Tensor, margin: float | None = None) -> torch.Tensor:
        """(N, K) penetration depths (>= 0) of tool points into link boxes and link points into tool
        boxes, inflated by ``margin``. All zero means no (modelled) self-collision."""
        cm = self.collision
        margin = cm.margin if margin is None else margin
        frames, _, _ = self.forward(q, base_T)
        G = frames[:, -1]
        tool_w = cm.tool_pts.to(G) @ G[:, :3, :3].transpose(1, 2) + G[:, None, :3, 3]  # (N, P, 3)
        out = []
        for i, c, h in cm.link_boxes:
            L = base_T.to(G) if i < 0 else frames[:, i]
            c, h = c.to(G), h.to(G)
            # tool points in the link frame vs the link box
            p_l = (tool_w - L[:, None, :3, 3]) @ L[:, :3, :3]
            out.append((margin - _box_sdf(p_l, c, h)).clamp_min(0))
            # link points in the gripper frame vs each tool box
            lp = _box_points(c, h)
            lp_w = lp @ L[:, :3, :3].transpose(1, 2) + L[:, None, :3, 3]
            lp_g = (lp_w - G[:, None, :3, 3]) @ G[:, :3, :3]
            for tc, th in cm.tool_boxes:
                out.append((margin - _box_sdf(lp_g, tc.to(G), th.to(G))).clamp_min(0))
        return torch.cat(out, 1)

    def collision_depth(self, q: torch.Tensor, base_T: torch.Tensor) -> torch.Tensor:
        """(N,) deepest modelled self-penetration in metres (no margin)."""
        if self.collision is None:
            return torch.zeros(q.shape[0], dtype=self.dtype)
        return self.collision_residual(q.to(self.dtype), base_T.to(self.dtype), margin=0.0).max(1).values

    # ------------------------------------------------------------------ forward kinematics
    def forward(self, q: torch.Tensor, base_T: torch.Tensor):
        """Body frames of shoulder..gripper.

        Args:
            q: (N, 5) arm joint positions.
            base_T: (N, 4, 4) world pose of the robot base body.
        Returns:
            frames: (N, 5, 4, 4) world poses of shoulder, upper_arm, lower_arm, wrist, gripper.
            axes: (N, 5, 3) joint axes in world. origins: (N, 5, 3) joint origins in world.
        """
        q = q.to(self.dtype)
        T = base_T.to(self.dtype)
        frames, axes, origins = [], [], []
        for i in range(5):
            Tj = T @ self._T0[i]
            axes.append(Tj[:, :3, 2])
            origins.append(Tj[:, :3, 3])
            T = Tj @ _rot_z(q[:, i])
            frames.append(T)
        return torch.stack(frames, 1), torch.stack(axes, 1), torch.stack(origins, 1)

    def gripper_pose(self, q: torch.Tensor, base_T: torch.Tensor) -> torch.Tensor:
        return self.forward(q, base_T)[0][:, -1]

    # ------------------------------------------------------------------ inverse kinematics
    def solve(
        self,
        q_init: torch.Tensor,
        base_T: torch.Tensor,
        point_g: torch.Tensor,
        target_w: torch.Tensor,
        axes: list[AxisTarget] = (),
        iters: int = 60,
        damping: float = 1e-4,
        q_rest: torch.Tensor | None = None,
        rest_weight: float = 0.0,
        pos_tol: float = 5e-4,
        axis_tol: float = 0.02,
        avoid_collisions: bool = True,
        collision_weight: float = 1.0,
        collision_tol: float = 1e-3,
    ) -> IKResult:
        """Levenberg-Marquardt IK on the 5 arm joints.

        Drives the gripper-frame point ``point_g`` to world ``target_w`` and each
        ``AxisTarget`` axis to its world direction, within joint limits.
        Over-constrained targets (more than 5 constraints) are solved in the weighted
        least-squares sense. ``q_rest``/``rest_weight`` add a soft pull to a posture.
        With a collision model, the gripper and camera mount are kept ``margin`` away from
        the base, shoulder, upper arm and forearm, and a solution only counts as converged
        if it is collision-free.
        """
        use_col = avoid_collisions and self.collision is not None
        N = q_init.shape[0]
        kw = dict(dtype=self.dtype, device=self.device)
        q = q_init.to(**kw).clone()
        base_T = base_T.to(**kw)
        point_g = point_g.to(**kw).expand(N, 3)
        target_w = target_w.to(**kw).expand(N, 3)
        ax = [(a.axis_g.to(**kw).expand(N, 3), a.dir_w.to(**kw).expand(N, 3), a.weight, a.dot) for a in axes]
        ax = [(u / u.norm(dim=-1, keepdim=True), d / d.norm(dim=-1, keepdim=True), w, c) for u, d, w, c in ax]
        if q_rest is not None:
            q_rest = q_rest.to(**kw).expand(N, 5)
        lam = torch.full((N, 1, 1), damping, **kw)
        eye = torch.eye(5, **kw).expand(N, 5, 5)

        def residual_and_jac(q):
            frames, jax, jorg = self.forward(q, base_T)
            G = frames[:, -1]
            p = (G[:, :3, :3] @ point_g[..., None])[..., 0] + G[:, :3, 3]
            rows_r, rows_J = [p - target_w], [torch.cross(jax, (p[:, None] - jorg), dim=-1).transpose(1, 2)]
            for u_g, d_w, w, c in ax:
                u = (G[:, :3, :3] @ u_g[..., None])[..., 0]
                du = torch.cross(jax, u[:, None].expand(-1, 5, -1), dim=-1)  # (N, 5, 3): d u / d q_i
                if c is None:
                    rows_r.append(w * (u - d_w))
                    rows_J.append(w * du.transpose(1, 2))
                else:
                    rows_r.append(w * ((u * d_w).sum(-1, keepdim=True) - c))
                    rows_J.append(w * (du @ d_w[..., None]).transpose(1, 2))
            if q_rest is not None and rest_weight > 0:
                rows_r.append(rest_weight * (q - q_rest))
                rows_J.append(rest_weight * eye)
            if use_col:
                rc = self.collision_residual(q, base_T)
                eps = 1e-4
                Jc = torch.stack([(self.collision_residual(q + eps * eye[:, i], base_T) - rc) / eps for i in range(5)], -1)
                rows_r.append(collision_weight * rc)
                rows_J.append(collision_weight * Jc)
            return torch.cat(rows_r, 1), torch.cat(rows_J, 1), p, G

        r, J, _, _ = residual_and_jac(q)
        cost = (r * r).sum(1)
        for _ in range(iters):
            JtJ = J.transpose(1, 2) @ J
            g = J.transpose(1, 2) @ r[..., None]
            dq = -torch.linalg.solve(JtJ + lam * (eye + torch.diag_embed(JtJ.diagonal(dim1=1, dim2=2))), g)[..., 0]
            q_new = torch.clamp(q + dq, self.q_lower, self.q_upper)
            r_new, J_new, _, _ = residual_and_jac(q_new)
            cost_new = (r_new * r_new).sum(1)
            better = cost_new < cost
            q = torch.where(better[:, None], q_new, q)
            r = torch.where(better[:, None], r_new, r)
            J = torch.where(better[:, None, None], J_new, J)
            cost = torch.where(better, cost_new, cost)
            lam = torch.where(better[:, None, None], lam * 0.3, lam * 10).clamp(1e-9, 1e3)

        frames, _, _ = self.forward(q, base_T)
        G = frames[:, -1]
        p = (G[:, :3, :3] @ point_g[..., None])[..., 0] + G[:, :3, 3]
        pos_err = (p - target_w).norm(dim=-1)
        axis_err = torch.zeros(N, **kw)
        for u_g, d_w, _, c in ax:
            u = (G[:, :3, :3] @ u_g[..., None])[..., 0]
            ang = torch.acos(torch.clamp((u * d_w).sum(-1), -1, 1))
            if c is not None:
                ang = (ang - math.acos(max(-1.0, min(1.0, c)))).abs()
            axis_err = torch.maximum(axis_err, ang)
        converged = (pos_err < pos_tol) & (axis_err < axis_tol)
        col_depth = self.collision_depth(q, base_T) if self.collision is not None else torch.zeros(N, **kw)
        if use_col:
            converged = converged & (col_depth < collision_tol)
        return IKResult(q=q, pos_err=pos_err, axis_err=axis_err, converged=converged, collision=col_depth)


def pose_to_T(pos: torch.Tensor, quat_xyzw: torch.Tensor) -> torch.Tensor:
    return _homog(quat_xyzw_to_matrix(quat_xyzw), pos)
