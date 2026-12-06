# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import numpy as np


import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from scipy.spatial.transform import Rotation as _R
euler_angles_to_quat = lambda a, degrees=True: tuple(_R.from_euler("xyz", a, degrees=degrees).as_quat().tolist())  # Isaac Lab 3.x: xyzw
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm

from sim_to_real_so101 import assets
from sim_to_real_so101.assets.so101 import S0101_CONTACT_GRASP_CFG
from sim_to_real_so101.mdp import (
    reset_vials_rack,
    reset_vials_rack_random_layout,
    randomize_sky_light,
    ROBOT_COLORS,
    randomize_mat_rotation,
    randomize_robot_color,
    VIAL_CAP_COLORS,
    randomize_vial_cap_color,
    randomize_camera_focal_length,
    any_vial_grasped,
    vial_placed_on_rack,
    vial_placed_on_rack_termination,
    time_out,
)

from .so101_env_cfg import EventCfg
from .task_env_cfg import (
    SO101TaskSceneCfg,
    SO101TaskEnvCfg,
    TaskEventCfg,
    TaskObservationsCfg,
    camera_object,
)

assets_path = os.path.dirname(os.path.abspath(assets.__file__))

manipulation_object_base = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ManipulationObject",
    spawn=sim_utils.UsdFileCfg(usd_path=""),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.06),
    ),
)

vial = manipulation_object_base.replace()
vial.spawn.usd_path = f"{assets_path}/usd/Vial_opaque.usda"
vial.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.02)
vial.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(angular_damping=100.0)


rack = manipulation_object_base.replace()
rack.prim_path = "{ENV_REGEX_NS}/VialRack"
rack.spawn.usd_path = f"{assets_path}/usd/Vial_rack_simple.usda"
rack.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.2)

vial.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.02)
vial.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(angular_damping=100.0)
VIAL_SPAWN_Z = 0.05


@configclass
class VialsToRackSceneCfg(SO101TaskSceneCfg):
    # Override robot with contact sensors enabled
    robot: ArticulationCfg = S0101_CONTACT_GRASP_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    vial_1 = vial.replace()
    vial_1.prim_path = "{ENV_REGEX_NS}/Vial_1"
    vial_1.init_state.pos = (0.23, -0.08, VIAL_SPAWN_Z)
    vial_1.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    vial_2 = vial.replace()
    vial_2.prim_path = "{ENV_REGEX_NS}/Vial_2"
    vial_2.init_state.pos = (0.23, 0, VIAL_SPAWN_Z)
    vial_2.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    vial_3 = vial.replace()
    vial_3.prim_path = "{ENV_REGEX_NS}/Vial_3"
    vial_3.init_state.pos = (0.23, -0.16, VIAL_SPAWN_Z)
    vial_3.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    rack_left = rack.replace()
    rack_left.prim_path = "{ENV_REGEX_NS}/Rack_Left"
    rack_left.init_state.pos = (0.18, 0.08, 0.06)

    # Contact sensor on gripper jaw to detect vial grasping
    contact_grasp = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        update_period=0.0,
        history_length=1,
        debug_vis=False,
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/Vial_1",
            "{ENV_REGEX_NS}/Vial_2",
            "{ENV_REGEX_NS}/Vial_3",
        ],
    )


@configclass
class VialsToRackDRSceneCfg(VialsToRackSceneCfg):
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
class VialsToRackEventCfg(TaskEventCfg):
    """Configuration for events."""

    reset_vials_setup = EventTerm(
        func=reset_vials_rack,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "rack_pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "yaw": (-0.5, 0.5),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (0.0, 0.0),
            },
            "fixed_vial_z": 0.05,
        },
    )


@configclass
class VialsToRackEventDRCfg(VialsToRackEventCfg):

    # Random layout: the rack and the vials go anywhere in the arm's workspace with random yaw,
    # without overlapping (replaces the fixed layout with small offsets of the non-DR tasks).
    reset_vials_setup = EventTerm(
        func=reset_vials_rack_random_layout,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "vial_radius_range": (0.17, 0.30),  # vial centre distance from the base's yaw axis (m)
            "rack_radius_range": (0.22, 0.29),  # rack centre distance from the base's yaw axis (m)
            "bearing_range": (-1.3, 1.3),  # rad from +x, ~±75 deg in front of the robot
            "table_x_range": (0.06, 0.34),  # far edge kept inside the external camera view
            "table_y_range": (-0.22, 0.22),
            "gap": 0.035,  # free table between a vial and the rack / other vials
            "fixed_vial_z": 0.05,
        },
    )

    reset_set_robot_visual_material = EventTerm(
        func=randomize_robot_color,
        mode="reset",
        params={
            "color_names": list(ROBOT_COLORS.keys()),
        },
    )

    reset_vial_cap_color = EventTerm(
        func=randomize_vial_cap_color,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "color_names": list(VIAL_CAP_COLORS.keys()),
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
            "yaw_range": (-0.3, 0.3),  # ±17° rotation
            "asset_cfg": SceneEntityCfg("mat"),
        },
    )


@configclass
class VialsToRackObservationsCfg(TaskObservationsCfg):
    """Configuration for observations."""

    @configclass
    class SubtaskCfg(ObsGroup):
        """Observations for subtask tracking."""

        vial_grasped = ObsTerm(
            func=any_vial_grasped,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "vials": ["vial_1", "vial_2", "vial_3"],
                "min_height": 0.055,  # 5.5 cm - check debug output for actual resting height
                "warmup_steps": 30,
                "force_threshold": 2,  # N
            },
        )

        vial_placed = ObsTerm(
            func=vial_placed_on_rack,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "vials": ["vial_1", "vial_2", "vial_3"],
                "rack_name": "rack_left",
                "warmup_steps": 30,
                "grasp_history_window": 20,
                "force_threshold": 2,  # N
                # Rack local dimensions from Vial_rack_simple.usda extent
                "rack_local_x_min": 0.0,
                "rack_local_x_max": 0.12,
                "rack_local_y_min": 0.0,
                "rack_local_y_max": 0.12,
                # Slot entry at local z=0.1; vial center must be below this
                "rack_local_z_max": 0.1,
                # abs(vial_up_z) must exceed this (vial is vertical, not on its side)
                "vertical_threshold": 0.7,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class VialsToRackTerminationsCfg:
    """Termination terms for the vials to tray evaluation task."""

    time_out = DoneTerm(
        func=time_out,
        time_out=True,
    )

    success = DoneTerm(
        func=vial_placed_on_rack_termination,
        time_out=False,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack_name": "rack_left",
            "warmup_steps": 30,
            "grasp_history_window": 20,
            "force_threshold": 2,  # N
            "rack_local_x_min": 0.0,
            "rack_local_x_max": 0.12,
            "rack_local_y_min": 0.0,
            "rack_local_y_max": 0.12,
            "rack_local_z_max": 0.1,
            "vertical_threshold": 0.7,
        },
    )



@configclass
class VialsToRackEnvCfg(SO101TaskEnvCfg):
    """
    Base config.
    """
    scene: VialsToRackSceneCfg = VialsToRackSceneCfg()
    events: VialsToRackEventCfg = VialsToRackEventCfg()
    observations: VialsToRackObservationsCfg = VialsToRackObservationsCfg()


@configclass
class VialsToRackDREnvCfg(VialsToRackEnvCfg):
    """
    Domain Randomization config.
    """
    scene: VialsToRackDRSceneCfg = VialsToRackDRSceneCfg()
    events: VialsToRackEventDRCfg = VialsToRackEventDRCfg()



@configclass
class VialsToRackEvalEnvCfg(VialsToRackEnvCfg):
    """
    Eval config.
    """
    terminations: VialsToRackTerminationsCfg = VialsToRackTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 450 / 60.0


@configclass
class VialsToRackEvalDREnvCfg(VialsToRackDREnvCfg):
    """
    Eval config with Domain Randomization.
    """
    terminations: VialsToRackTerminationsCfg = VialsToRackTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 450 / 60.0


##
# No-walls variants: no mat and no lightbox box; a 0.74 x 1.20 m table with a beige back wall
# and a wooden floor 0.75 m below the table top (assets/usd/room.usda).
##

# lightbox-rig-only.usda references lightbox-simple.usd and deactivates Top/Left/Right/Back/Base.
# RectLight and camera_mount (D455) are kept, so the lightbox_light and camera_external_D455
# prim paths still resolve.
lightstudio_rig_only = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/LightStudio",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{assets_path}/usd/lightbox-rig-only.usda",
    ),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.1, 0, 0.0257)),
)

# Table + back wall + floor, authored in env coordinates (dimensions are documented in the file).
room_cfg = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Room",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{assets_path}/usd/room.usda",
    ),
)


# Robot with TheRobotStudio's SO101 Wrist Cam Hex-Nut Mount (32x32 UVC module) instead of the original wrist
# camera mount. SO-ARM101-USD-hexnut-cam.usda sublayers SO-ARM101-USD.usd, disables the old mount and bolts the
# new one onto the wrist roll's two hex-nut recesses (details in the file's doc string).
hexnut_robot = S0101_CONTACT_GRASP_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=S0101_CONTACT_GRASP_CFG.spawn.replace(
        usd_path=f"{assets_path}/usd/SO-ARM101-USD-hexnut-cam.usda",
    ),
)

# Wrist camera on that mount, in the gripper link frame (opengl convention, -Z = view direction):
# lens in front of the mount's camera plate, 69 mm out from the wrist roll's side face, looking along the
# gripper towards the jaws, tilted 25.03 deg off the gripper axis by the plate (the old mount was 45 deg).
# Lens fitted to a frame from the real wrist camera (16:9): HFOV 51.1 deg / VFOV 30.1 deg, matching both the jaw tips'
# height in the image and the finger widths with this pose. The real image centre sits right of the optical axis
# (the fixed jaw appears 11% of the width further right than with a centred sensor), modelled as an aperture offset.
HEXNUT_EGO_FOCAL = 21.92  # mm, with horizontal_aperture 20.955 mm -> HFOV 51.1 deg
hexnut_camera_ego = camera_object.replace(
    prim_path="{ENV_REGEX_NS}/Robot/gripper/gripper_cam",
    height=360,
    width=640,
    spawn=camera_object.spawn.replace(
        focal_length=HEXNUT_EGO_FOCAL,
        horizontal_aperture=20.955,
        horizontal_aperture_offset=-2.35,
    ),
    offset=TiledCameraCfg.OffsetCfg(
        pos=(0.0025, 0.06925, -0.00223),
        rot=euler_angles_to_quat(np.array([-25.03, 0, 0]), degrees=True),
        convention="opengl",
    ),
)


@configclass
class VialsToRackNoWallsSceneCfg(VialsToRackSceneCfg):
    robot: ArticulationCfg = hexnut_robot.replace()
    camera_ego = hexnut_camera_ego.replace()
    lightstudio = lightstudio_rig_only.replace()
    room = room_cfg.replace()
    mat: AssetBaseCfg | None = None


@configclass
class VialsToRackNoWallsDRSceneCfg(VialsToRackDRSceneCfg):
    robot: ArticulationCfg = hexnut_robot.replace()
    camera_ego = hexnut_camera_ego.replace()
    lightstudio = lightstudio_rig_only.replace()
    room = room_cfg.replace()
    mat: AssetBaseCfg | None = None


# +-10% around the fitted wrist lens (the base range 12-15 mm was centred on the old 13.5 mm lens)
hexnut_ego_fov_term = EventTerm(
    func=randomize_camera_focal_length,
    mode="reset",
    params={
        "focal_length_range": (HEXNUT_EGO_FOCAL * 0.9, HEXNUT_EGO_FOCAL * 1.1),
        "asset_cfg": SceneEntityCfg("camera_ego"),
    },
)


@configclass
class VialsToRackNoWallsEventCfg(VialsToRackEventCfg):
    # the mat is gone, so drop its randomization term
    reset_mat_rotation = None
    reset_camera_ego_fov = hexnut_ego_fov_term.replace()


@configclass
class VialsToRackNoWallsEventDRCfg(VialsToRackEventDRCfg):
    reset_mat_rotation = None
    reset_camera_ego_fov = hexnut_ego_fov_term.replace()


@configclass
class VialsToRackNoWallsEnvCfg(VialsToRackEnvCfg):
    """
    Vials to rack on the bare lightbox base: no mat, no walls/ceiling.
    """
    scene: VialsToRackNoWallsSceneCfg = VialsToRackNoWallsSceneCfg()
    events: VialsToRackNoWallsEventCfg = VialsToRackNoWallsEventCfg()


@configclass
class VialsToRackNoWallsDREnvCfg(VialsToRackDREnvCfg):
    """
    No-walls variant with Domain Randomization (HDRI sky light is now visible behind the table).
    """
    scene: VialsToRackNoWallsDRSceneCfg = VialsToRackNoWallsDRSceneCfg()
    events: VialsToRackNoWallsEventDRCfg = VialsToRackNoWallsEventDRCfg()
