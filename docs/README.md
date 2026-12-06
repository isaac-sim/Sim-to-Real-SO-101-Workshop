# Docs: lessons learned

Notes from running this workshop on hardware and software newer than the course targets.
Each page covers one area: what broke, why, and what fixed it.

| Page | Covers |
|---|---|
| [isaac-lab-3-port.md](isaac-lab-3-port.md) | Code changes needed to run the workshop on Isaac Lab 3.0 (Isaac Sim 6.x) |
| [docker-and-environment.md](docker-and-environment.md) | Driver/Isaac Sim compatibility, the container's Python environment, dependency pins, and run flags |
| [recording-and-upload.md](recording-and-upload.md) | Recording LeRobot datasets in sim (keys, empty-dataset traps) and uploading them to the Hugging Face Hub |
| [domain-randomization.md](domain-randomization.md) | What each task randomizes on reset (poses, lights, cameras, robot and vial cap colors) and how to change it |

## Quick check after any change

Inside the sim container (`teleop`), all eight tasks should finish with `SMOKE DONE`:

```bash
for t in Lerobot-So101-Teleop-Base Lerobot-So101-Teleop-Task \
         Lerobot-So101-Teleop-Vials-To-Rack Lerobot-So101-Teleop-Vials-To-Rack-DR \
         Lerobot-So101-Teleop-Vials-To-Rack-NoWalls Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR \
         Lerobot-So101-Teleop-Vials-To-Rack-Eval Lerobot-So101-Teleop-Vials-To-Rack-DR-Eval; do
  python -m sim_to_real_so101.scripts.smoke_test --task "$t" --steps 240 2>&1 | grep SMOKE
done
```

The script is [smoke_test.py](../source/sim_to_real_so101/scripts/smoke_test.py). It runs headless, needs no leader arm,
and forces a reset every 40 steps so the randomization code runs.

## Adding a lesson

Add it to the page for its area, or start a new page and list it in the table above. Write each one as
**symptom → cause → fix**, and include the exact error text so it can be found by searching.
