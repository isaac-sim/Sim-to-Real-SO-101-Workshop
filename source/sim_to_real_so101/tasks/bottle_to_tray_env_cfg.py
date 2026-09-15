
"""Plastic water-bottle pick-and-place scene.

Reuses the shared lightbox / cameras from ``SO101TaskSceneCfg``. Does not
modify the vials-to-rack scene.

Launch:
    lerobot_agent --task Lerobot-So101-Teleop-Bottle-To-Tray \\
        --task_name "Pick up the plastic water bottle and place it in the box"
"""
import os
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm

from sim_to_real_so101 import assets
from sim_to_real_so101.assets.so101 import S0101_CONTACT_GRASP_CFG
from sim_to_real_so101.mdp import (
    reset_bottle_tray,
    randomize_sky_light,
    ROBOT_COLORS,
    randomize_mat_rotation,
    randomize_robot_color,
    any_object_grasped,
    object_placed_on_target,
    object_placed_on_target_termination,
    time_out,
)

from .task_env_cfg import (
    SO101TaskSceneCfg,
    SO101TaskEnvCfg,
    TaskEventCfg,
    TaskObservationsCfg,
)

assets_path = os.path.dirname(os.path.abspath(assets.__file__))

# white_bottle.usdz.temp.usd: origin at the base, native size ~134 mm diameter x 411 mm tall.
# SO-101 gripper cannot close on that, so we scale to ~40 mm diameter.
BOTTLE_NATIVE_DIAMETER = 0.13388
BOTTLE_NATIVE_HEIGHT = 0.41130
BOTTLE_SCALE = 0.040 / BOTTLE_NATIVE_DIAMETER
BOTTLE_HEIGHT = BOTTLE_NATIVE_HEIGHT * BOTTLE_SCALE
BOTTLE_RADIUS = 0.040 / 2.0
BOTTLE_MASS = 0.03

# Kit1_Box.usd: origin at bottom center, 150 x 150 x 50 mm.
BOX_SIZE = (0.15, 0.15, 0.05)
TABLE_Z = 0.032
# Bottle USD origin is the base, so spawn on the mat (tiny lift to avoid mesh intersection).
BOTTLE_SPAWN_Z = TABLE_Z + 0.002
BOX_CENTER = (0.18, 0.10)

manipulation_object_base = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ManipulationObject",
    spawn=sim_utils.UsdFileCfg(usd_path=""),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.06),
    ),
)

bottle = manipulation_object_base.replace()
bottle.spawn.usd_path = f"{assets_path}/usd/white_bottle.usdz.temp.usd"
bottle.spawn.scale = (BOTTLE_SCALE, BOTTLE_SCALE, BOTTLE_SCALE)
bottle.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=BOTTLE_MASS)
bottle.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
    angular_damping=10.0,
    max_linear_velocity=2.0,
)
bottle.spawn.collision_props = sim_utils.CollisionPropertiesCfg()

tray_cfg = manipulation_object_base.replace()
tray_cfg.prim_path = "{ENV_REGEX_NS}/Tray"
tray_cfg.spawn.usd_path = f"{assets_path}/usd/Kit1_Box.usd"
tray_cfg.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.25)
tray_cfg.spawn.collision_props = sim_utils.CollisionPropertiesCfg()


@configclass
class BottleToTraySceneCfg(SO101TaskSceneCfg):
    robot: ArticulationCfg = S0101_CONTACT_GRASP_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    bottle_1 = bottle.replace()
    bottle_1.prim_path = "{ENV_REGEX_NS}/Bottle_1"
    bottle_1.init_state.pos = (0.24, -0.10, BOTTLE_SPAWN_Z)
    bottle_1.init_state.rot = euler_angles_to_quat(np.array([0, 0, 0]), degrees=True)

    tray_left = tray_cfg.replace()
    tray_left.prim_path = "{ENV_REGEX_NS}/Tray"
    tray_left.init_state.pos = (BOX_CENTER[0], BOX_CENTER[1], TABLE_Z)

    contact_grasp = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        update_period=0.0,
        history_length=1,
        debug_vis=False,
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/Bottle_1",
        ],
    )


@configclass
class BottleToTrayDRSceneCfg(BottleToTraySceneCfg):
    sky_light = AssetBaseCfg(
        prim_path="/World/sky_light",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            texture_file=f"{assets_path}/hdri/moon_lab_1k.exr",
            visible_in_primary_ray=False,
            enable_color_temperature=True,
            color_temperature=6500.0,
        ),
    )

    def __post_init__(self) -> None:
        super().__post_init__()


@configclass
class BottleToTrayEventCfg(TaskEventCfg):
    """Reset bottles on the table and jitter the tray pose."""

    reset_bottle_setup = EventTerm(
        func=reset_bottle_tray,
        mode="reset",
        params={
            "bottles": ["bottle_1"],
            "tray": "tray_left",
            "tray_pose_range": {
                "x": (-0.03, 0.03),
                "y": (-0.02, 0.02),
                "yaw": (-0.4, 0.4),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.03, 0.03),
                # Sample full side-lying as well as upright / tilted.
                "roll": (-np.pi / 2, np.pi / 2),
                "pitch": (-np.pi / 2, np.pi / 2),
                "yaw": (-np.pi, np.pi),
            },
            "fixed_bottle_z": BOTTLE_SPAWN_Z,
            "table_z": TABLE_Z + 0.002,
            "bottle_aabb_min": (-BOTTLE_RADIUS, -BOTTLE_RADIUS, 0.0),
            "bottle_aabb_max": (BOTTLE_RADIUS, BOTTLE_RADIUS, BOTTLE_HEIGHT),
        },
    )


@configclass
class BottleToTrayEventDRCfg(BottleToTrayEventCfg):

    reset_set_robot_visual_material = EventTerm(
        func=randomize_robot_color,
        mode="reset",
        params={
            "color_names": list(ROBOT_COLORS.keys()),
        },
    )

    reset_sky_light = EventTerm(
        func=randomize_sky_light,
        mode="reset",
        params={
            "exposure_range": (-4.0, 3.0),
            "temperature_range": (2500.0, 9500.0),
            "textures_root": f"{assets_path}/hdri",
            "asset_cfg": SceneEntityCfg("sky_light"),
        },
    )

    reset_mat_rotation = EventTerm(
        func=randomize_mat_rotation,
        mode="reset",
        params={
            "yaw_range": (-0.3, 0.3),
            "asset_cfg": SceneEntityCfg("mat"),
        },
    )


_PLACE_PARAMS = {
    "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
    "objects": ["bottle_1"],
    "target_name": "tray_left",
    "warmup_steps": 30,
    "grasp_history_window": 20,
    "force_threshold": 2,
    # Kit1_Box origin is bottom-center; inner well is 150 x 150 mm.
    "local_x_min": -0.055,
    "local_x_max": 0.055,
    "local_y_min": -0.055,
    "local_y_max": 0.055,
    # Bottle origin is the base; sitting on the box floor is local z ~ 0.
    "local_z_min": -0.01,
    "local_z_max": 0.035,
    "vertical_threshold": 0.7,
}


@configclass
class BottleToTrayObservationsCfg(TaskObservationsCfg):
    """Configuration for observations."""

    @configclass
    class SubtaskCfg(ObsGroup):
        """Observations for subtask tracking."""

        bottle_grasped = ObsTerm(
            func=any_object_grasped,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "objects": ["bottle_1"],
                "min_height": TABLE_Z + 0.02,
                "warmup_steps": 30,
                "force_threshold": 2,
            },
        )

        bottle_placed = ObsTerm(
            func=object_placed_on_target,
            params=dict(_PLACE_PARAMS),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class BottleToTrayTerminationsCfg:
    """Termination terms for bottle-to-tray evaluation."""

    time_out = DoneTerm(
        func=time_out,
        time_out=True,
    )

    success = DoneTerm(
        func=object_placed_on_target_termination,
        time_out=False,
        params=dict(_PLACE_PARAMS),
    )


@configclass
class BottleToTrayEnvCfg(SO101TaskEnvCfg):
    """Teleop / data-collection config for plastic water-bottle pick-and-place."""

    scene: BottleToTraySceneCfg = BottleToTraySceneCfg()
    events: BottleToTrayEventCfg = BottleToTrayEventCfg()
    observations: BottleToTrayObservationsCfg = BottleToTrayObservationsCfg()


@configclass
class BottleToTrayDREnvCfg(BottleToTrayEnvCfg):
    """Domain randomization config."""

    scene: BottleToTrayDRSceneCfg = BottleToTrayDRSceneCfg()
    events: BottleToTrayEventDRCfg = BottleToTrayEventDRCfg()


@configclass
class BottleToTrayEvalEnvCfg(BottleToTrayEnvCfg):
    """Eval config without extra domain randomization."""

    terminations: BottleToTrayTerminationsCfg = BottleToTrayTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 450 / 60.0


@configclass
class BottleToTrayEvalDREnvCfg(BottleToTrayDREnvCfg):
    """Eval config with domain randomization."""

    terminations: BottleToTrayTerminationsCfg = BottleToTrayTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 450 / 60.0
