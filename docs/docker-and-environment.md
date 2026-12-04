# Docker image and environment

## Driver vs. Isaac Sim version

**Symptom:** the stock container (`isaac-lab:2.3.2`, Isaac Sim 5.1) segfaults in `librtx.scenedb` at startup.
**Host:** Ubuntu 24.04, kernel 7.0, RTX 4090 Laptop, NVIDIA driver 595.99. Isaac Sim 6.2 standalone runs fine on the same host.
**Likely cause (not proven):** driver 595 is too new for Isaac Sim 5.1's RTX. PRIME offload env vars did not help.

**What we did:** moved the container to `nvcr.io/nvidia/isaac-lab:3.0.0` (Isaac Sim 6.x), which needed the code port
in [isaac-lab-3-port.md](isaac-lab-3-port.md).
**Untried alternative:** install driver 580 and keep the stock course container with no code changes.

## Isaac Lab 3.0 has two Pythons. Install into the venv.

**Symptom:** the image builds and `zero_agent` runs, but `import lerobot` fails at runtime, and draccus/torchcodec
come back at unexpected versions.

**Cause:** in 3.0 the runtime interpreter is **`/opt/isaaclab-venv/bin/python`** (via `isaaclab.sh -p`).
The course Dockerfile installs with `$PYTHON=/workspace/isaaclab/_isaac_sim/python.sh`, which is Isaac Sim's
bundled **Kit** Python, a separate environment (in this image: numpy 2.3 / torch 2.15 in Kit, numpy 2.5 / torch 2.11 in the venv).
Kit's `site-packages` is on the venv's `sys.path` (after the venv's own), so:
- plain packages installed into Kit leak through *when the venv lacks them*, at the wrong versions
  (for example, torchcodec 0.5, which can't load against torch 2.11);
- editable installs (`pip install -e`, like LeRobot) **never appear**. Their `.pth` file is only processed
  in a real site directory, not in a `PYTHONPATH` entry;
- the `pip freeze` constraints file is taken from the wrong environment.

**Fix:** in `docker/sim/Dockerfile`, set `ENV PYTHON=/opt/isaaclab-venv/bin/python` (and put
`/opt/isaaclab-venv/bin` on `PATH`). In `entrypoint.sh`, the `/usr/local/bin/python` wrapper calls
`/workspace/isaaclab/isaaclab.sh -p "$@"`.

**Check:** `isaaclab.sh -p -c "import sys, lerobot; print(sys.executable, lerobot.__file__)"`.

## Dependency pins for the 3.0 base

| Package | Pin | Why |
|---|---|---|
| constraints file | `pip freeze` of the **venv** | Keeps pip from replacing the base image's numpy/torch/torchvision/lxml/packaging/imageio. Don't hard-code 2.x-era versions (numpy 1.26, torch 2.7). |
| `torchcodec` | `==0.11.1` | Must match torch 2.11. The course's `<0.6` fails with "Could not load libtorchcodec". 0.11.1 and 0.12.0 load with the FFmpeg 7.1 libs from the Dockerfile; 0.10.0 and 0.11.0 didn't in our test. |
| `transformers` | `>=4.57.1,<5` | LeRobot `e670ac5` caps `huggingface-hub<0.36`, which downgrades the base image's 1.x. `transformers` 5.x then fails with `cannot import name 'is_offline_mode' from 'huggingface_hub'` on `import lerobot.policies` (via the GR00T policy). 4.57.x is LeRobot's own `transformers-dep` range. Isaac Lab only imports transformers lazily, for `image_features`. |

The pip resolver still prints "lerobot 0.4.3 requires torch<2.8 / torchvision<0.23 / ..." conflicts. LeRobot is
installed `--no-deps` and these are its upper caps. Imports and the code paths we use work regardless.

## Running

- **Window:** add `--viz kit` to any script. Without it Isaac Lab 3.0 runs headless.
- **Interactive shell:** `python` is aliased to `isaaclab.sh -p` by the base image's `.bashrc`. Non-interactive
  `docker exec` gets the `/usr/local/bin/python` wrapper from the entrypoint.
- **Expected harmless log noise:** `Joystick with unknown remapping detected`, `pxr.Semantics is deprecated`,
  `readTransformsFromFabricInRenderDelegate and geometry streaming are enabled together`.

## Laptop performance

The RTX log flags `CPU performance profile is set to powersave` and `PCIe link generation current (2) ... maximum (4)`.
The GPU was seen capped at 35 W. Plug in and switch to the performance power profile before benchmarking or
collecting data. Otherwise simulation start alone takes ~17 s and rendering is slow.
