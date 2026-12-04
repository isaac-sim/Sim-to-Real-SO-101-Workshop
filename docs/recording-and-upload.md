# Recording datasets and uploading them to the Hugging Face Hub

How `lerobot_agent.py` records LeRobot datasets in sim, the traps that leave you with empty datasets,
and how to upload a finished one.

## How recording works

```bash
python -m sim_to_real_so101.scripts.lerobot_agent \
  --task Lerobot-So101-Teleop-Vials-To-Rack-DR --viz kit \
  --port $TELEOP_PORT --robot_id $TELEOP_ID \
  --repo_id filesmuggler/<name> --repo_root datasets/<name> \
  --task_name "Pick up the vial and place it in the rack"
```

Recording is only on when `--repo_id`, `--repo_root` **and** `--task_name` are all given. At startup the
script creates `datasets/<name>/meta/info.json` with `total_episodes: 0`. That file alone is not a recording.

Keys (only while the **Isaac Sim window has focus**, which requires `--viz kit`):

| Key | Effect | Log line |
|---|---|---|
| `S` | start recording | `[INFO]: Started recording.` |
| `S` again | stop and queue the episode for saving | `Stopped recording.` → `Episode added to queue.` |
| `R` | reset the world (also stops and saves a running recording) | `Reset world...` |
| `C` | cancel the running recording and discard it | `Episode cancelled.` |

Saving runs in a background thread: `[ASYNC] received episode from queue...`, a `Processing frames`
progress bar, then **`[INFO]: Episode N saved.`** Only then is the episode on disk. The thread is a daemon:
**Ctrl+C before that line kills the save** and the episode is lost. Buffers hold up to 2 minutes (3600 frames
at 30 fps) per episode; frames beyond that are skipped.

## Lessons learned

**Empty datasets (`total_episodes: 0`).**
Cause: no episode was ever stopped and saved. Either the keys went to another window, S was only pressed
once, C was used, or the script was killed before `Episode N saved.`
Check: `python3 -c "import json; print(json.load(open('datasets/<name>/meta/info.json'))['total_episodes'])"`.

**"Failed to initialize dataset. folder already exists".**
Cause: an *empty* dataset folder can't be reopened. LeRobot finds no local episodes, falls back to the Hub,
and fails (`RepositoryNotFoundError 401`). A folder that already has episodes reopens fine, and new episodes
are appended.
Fix: delete the empty folder, or record under a new name. Folders written by the container are root-owned,
so delete them from inside the container: `rm -rf datasets/<name>`.

**Recording works on Isaac Lab 3.0.** It was verified headless on 2026-12-04 by pushing 60 frames from
`Vials-To-Rack` and sending the same stop event the S key sends. Result: `total_episodes: 1`, data parquet,
stats, and one MP4 per camera (`ego`, `external_D455`). RGB observations are `uint8` 0–255; the `float32`
in the printed Gym observation space is only the declared space.

## Uploading to the Hugging Face Hub

Run inside the teleop container (it has `lerobot` and the `hf` CLI):

```bash
# 1. log in with a token that has write access: https://huggingface.co/settings/tokens
hf auth login

# 2. push (repo id is your Hub user/name, regardless of --repo_id used while recording)
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
LeRobotDataset('filesmuggler/<name>', root='datasets/<name>').push_to_hub(private=True)
"
```

Then check `https://huggingface.co/datasets/filesmuggler/<name>`.

- **Use `push_to_hub`, not a plain `hf upload`.** It also creates the `v3.0` codebase-version tag that LeRobot
  needs to load the dataset from the Hub, plus a dataset card. Useful options: `private`, `tags=[...]`,
  `push_videos=False` (data only), `upload_large_folder=True` (big datasets, resumable).
- **The login doesn't survive a container restart**, because only the calibration subfolder of
  `~/.cache/huggingface` is mounted. Either log in again, or add `-e HF_TOKEN=hf_...` to `docker run`.
- To load it elsewhere: `LeRobotDataset('filesmuggler/<name>')`.
