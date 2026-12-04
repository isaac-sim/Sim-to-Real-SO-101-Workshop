# Porting the workshop to Isaac Lab 3.0

The course targets `isaac-lab:2.3.2` (Isaac Sim 5.1). These are the breaks we hit moving to
`nvcr.io/nvidia/isaac-lab:3.0.0` (Isaac Sim 6.x), in the order they showed up, with the fix for each.
All four tasks pass the [smoke test](README.md#quick-check-after-any-change) after these changes.

## The big one: quaternions are now xyzw

**Symptom:** nothing crashes. Objects simply spawn with the wrong orientation.

**Cause:** Isaac Lab 3.x switched from `(w, x, y, z)` to `(x, y, z, w)` everywhere: `init_state.rot`
(default `(0, 0, 0, 1)`), camera `offset.rot`, `isaaclab.utils.math`, asset data, and frame views.

**Fixes:**
- **`euler_angles_to_quat`**: `isaacsim.core.utils.rotations` was removed. The replacement lambda in
  `task_env_cfg.py`, `vials_to_rack_env_cfg.py` and `assets/so101.py` must return **xyzw**:
  `tuple(Rotation.from_euler("xyz", a, degrees=True).as_quat().tolist())`. Don't pass `scalar_first=True`.
  `"xyz"` (lowercase, extrinsic) matches the old Isaac Sim default.
- **Code that reads USD `xformOp:orient` directly** (`randomize_camera_pose`): `Gf.Quatd` still takes
  `(real, i, j, k)` in its constructor. Convert explicitly when going between Gf and Isaac Lab tensors.
- **`Vt.QuatdArray` ↔ numpy** follows Gf's memory layout, which is already `(i, j, k, real)`, i.e. xyzw.
- Any hard-coded literal like `(1, 0, 0, 0)` is now a 180° rotation about x, not the identity.

**Check:** the smoke test prints `robot (pos, xyzw): [... 0, 0, 0.707, 0.707]`, a 90° yaw, matching `rot=euler(0, 0, 90)`.
Vials (`euler(0, 90, 0)`) show `(~0, 0.707, ~0, 0.707)` and rest on the table at z = 0.05.

## Removed or moved APIs

| Error / symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'isaacsim.core.prims'` | `XFormPrim` removed | `isaaclab.sim.views.UsdFrameView(prim_path)`. Use the USD variant for non-physics prims (mat, dome light, rack slot markers). `FrameView` picks a Fabric/physics backend instead. |
| `AttributeError: 'SimulationCfg' object has no attribute 'render'` | Render settings moved off `SimulationCfg` | Translucency and `carb_settings` go on each camera's `renderer_cfg` through `isaaclab_tasks.utils.presets.set_isaac_rtx_global_settings(cam.renderer_cfg, ...)`. They are process-global, so one camera is enough. `rendering_mode = "quality"` has no direct equivalent and was dropped. |
| `ImportError: cannot import name 'image' from ...mdp` | `mdp.image` split into class-based terms | `image_rgb` for `"rgb"`, `image_depth` for `"depth"`. Same behaviour for our params (RGB with `normalize=False` returns raw frames; depth normalize only zeroes inf/NaN). |
| `AttributeError: 'Asset' object has no attribute 'prim_paths'` | Non-physics scene entries (`AssetBaseCfg`) are now a plain `Asset` | `sim_utils.find_matching_prims(asset.cfg.prim_path)[0].GetPath().pathString`. `cfg.prim_path` is already env-regex-expanded. |
| `TypeError: object of type 'slice' has no len()` in a reset event | Event terms can receive `env_ids=slice(None)` for "all envs" | Normalize first (`_resolve_env_ids` in `mdp/resets.py`). |
| `RuntimeError: random_ expects 'from' to be less than 'to' ... to=0` in `reset_vials_rack` | Rack slot query matched zero prims: `find_matching_prims` now applies a **Python regex to the whole path**, so `top_*` means "top followed by underscores" | Use `top_[^/]*`. Review every glob-style prim pattern. |
| `DeprecationWarning` on `write_root_pose_to_sim` / `write_root_velocity_to_sim` | Renamed | Use `write_root_pose_to_sim_index(root_pose=..., env_ids=...)` and `write_root_velocity_to_sim_index(root_velocity=..., env_ids=...)`. |
| `default_root_state` deprecated | Split into pose and velocity | `data.default_root_pose`, `(N, 7)` = pos + xyzw quat. |
| Warning `env_cfg.viewer is deprecated` | Viewer moved | Still auto-forwarded in 3.0. The new home is `sim.default_visualizer_cfg = KitVisualizerCfg(eye=..., lookat=...)`. |

## Asset and sensor data are `ProxyArray`, not tensors

`asset.data.*`, `default_root_pose`, `scene.env_origins`, frame-view getters, and some sensor outputs return
`isaaclab.utils.warp.ProxyArray`. Indexing and some torch functions are bridged with deprecation warnings,
but `.clone()` is not, and passing one into `math_utils` is fragile. Use `.torch` (zero-copy). We use a
helper, `mdp/_compat.py::_t()`, that unwraps a `ProxyArray` and passes plain tensors through. Wrap at the
point of access: `_t(rack.data.root_quat_w)`.

## Launcher and CLI changes

- **No `--headless` flag.** 3.0 runs headless unless a Kit visualizer is requested: pass **`--viz kit`** to get a window.
  `DISPLAY` alone does nothing. `HEADLESS=1` forces headless.
- **No `--enable_cameras` CLI flag**, but `args_cli.enable_cameras = True` set in code (as the workshop
  scripts do) is still honoured by the Kit launcher. Without it, cameras fail with
  `Unable to create prim for graph at /Render/PostProcess/SDGPipeline` /
  `ValueError: Invalid object in Py_Graph in getWrappedGraphFromNode`. The real cause is earlier in
  the log: `unable to find match factory for engine: rtx` (non-rendering experience file).
- `AppLauncher` is deprecated in favour of `isaaclab.app.launch_simulation(cfg, args)`, which also auto-enables
  cameras by scanning the env config. `AppLauncher` still works in 3.0.
- Run scripts with **`isaaclab.sh -p`**. That's what the container's `python` alias and wrapper point to. Running
  `/opt/isaaclab-venv/bin/python` directly fails with "Isaac Sim is not installed or not found on PYTHONPATH".

## Still unverified on 3.0

Teleop with the leader arm (`lerobot_agent.py`), keyboard controls (`utils/keyboard.py` uses `omni.appwindow`,
so it needs `--viz kit`), and GR00T eval (`lerobot_eval.py`). They only consume the observation dicts the smoke
test already checks, but they haven't been run end to end. The dataset recorder itself *is* verified headless;
see [recording-and-upload.md](recording-and-upload.md).
