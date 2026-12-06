# What the tasks randomize on reset

Every reset runs the task's event terms (`mode="reset"`). This page lists what each vial task randomizes,
so you know what a recorded or evaluated episode can vary in. Values are taken from
`tasks/task_env_cfg.py` and `tasks/vials_to_rack_env_cfg.py`. Implementations are in `mdp/resets.py`.

## All vial tasks (`Vials-To-Rack`, `-Eval`, `-NoWalls`, and their DR variants)

| Event | What changes | Range |
|---|---|---|
| `reset_vials_setup` | Rack pose | x ±4 cm, y ±1 cm, yaw ±0.5 rad (±29°) |
| | Vial poses (lying on their side at z = 0.05 m) | x ±4 cm, y ±1 cm, roll ±0.3 rad |
| | One vial starts in a random rack slot | with probability 0.33 |
| `reset_lightbox_light_exposure` | Lightbox RectLight exposure | −3 to +1 EV |
| `reset_camera_ego_fov` | Wrist camera focal length | 12–15 mm (no-walls/hex-nut camera: 21.92 mm ±10%) |
| `reset_camera_external_pose` | External D455 mount pose | ±2 cm x/y, ±1 cm z, ±0.05 rad (±3°) roll/pitch/yaw |
| `reset_mat_rotation` | Mat yaw (not in no-walls tasks; they have no mat) | ±0.1 rad |
| `reset_set_robot_visual_material` | Robot color | orange only |

## Added or widened in the domain-randomized tasks (`-DR`, `-DR-Eval`, `-NoWalls-DR`)

| Event | What changes | Range |
|---|---|---|
| `reset_set_robot_visual_material` | Robot color (`ROBOT_COLORS`) | orange, teal, white, black |
| `reset_vial_cap_color` | Each vial's cap color, chosen independently (`VIAL_CAP_COLORS`) | blue, pink |
| `reset_sky_light` | HDRI dome light: texture (random `.exr` from `assets/hdri`), exposure, color temperature, yaw (per-texture range from `yaw_mapping.yaml`) | exposure −4 to +3 EV, 2500–9500 K |
| `reset_mat_rotation` | Mat yaw (not in no-walls) | ±0.3 rad (±17°) |

The `-Eval` task uses the non-DR events (orange robot, blue caps, no sky light). `-DR-Eval` uses the DR events.

## Vial cap colors

The caps are 3D-printed in blue and pink filament. `VIAL_CAP_COLORS` in `mdp/resets.py`:

| Name | RGB (`diffuse_color_constant`) | Hex | Notes |
|---|---|---|---|
| `blue` | (0.122, 0.322, 0.814) | `#1f52d0` | The cap color authored in `Vial_opaque.usda`. Non-DR tasks always show this. |
| `pink` | (0.814, 0.122, 0.468) | `#d01f77` | Same HSV saturation (0.851) and brightness (0.814) as the blue, hue moved from 222.6° to 330°. |

How it works: the event sets `inputs:diffuse_color_constant` on `<vial>/Looks/Vial_cap/Shader` (OmniPBR), the same
way robot color randomization sets the robot's material.

To change it:
- **Match the real filament:** replace the RGB value in `VIAL_CAP_COLORS`, for example with a value measured from a
  photo under the lightbox light. Values are 0–1 floats.
- **Add a filament color:** add an entry to `VIAL_CAP_COLORS`. The DR config uses all keys, so nothing else needs to change.
- **Fix one color for a task:** pass `"color_names": ["pink"]` in that task's `reset_vial_cap_color` params.

Verified on 2026-12-06: over 8 resets of `Vials-To-Rack-DR` the caps came out all blue, all pink and mixed.
`Vials-To-Rack` stayed all blue. Pink renders correctly in the external D455 camera.

## Lessons learned

- **Changing a material color on reset is cheap and needs no new USD**: set the shader input inside `Sdf.ChangeBlock()`.
  Find the shader path in the asset's `.usda` (`def Material` → `def Shader`) and append it to the entity's
  `cfg.prim_path`.
- **Event terms are inherited.** Put DR-only terms in `VialsToRackEventDRCfg`, and `-DR`, `-DR-Eval` and `-NoWalls-DR`
  all get them. To drop a term in a subclass, set it to `None` (as the no-walls variants do for `reset_mat_rotation`).
- **Test scripts must call `env.reset()` inside `torch.inference_mode()`** if they step inside it. Otherwise
  observation terms that update buffers in place (e.g. `any_vial_grasped`) fail with
  "Inplace update to inference tensor outside InferenceMode is not allowed".
