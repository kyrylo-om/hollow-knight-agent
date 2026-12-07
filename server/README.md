# server

Python tools for RecordMod recordings: inspect them, turn them into training arrays, and train a behavioral cloning (BC) policy. There is no live connection to the game yet.

## Setup

Python 3.10+.

```
cd server
pip install -r requirements.txt
```

## Recordings

RecordMod writes one `.bin` file per fight to `Recordings/` in the game's save-data folder. On Linux that is `~/.config/unity3d/Team Cherry/Hollow Knight/Recordings`. RecordMod logs the exact path when it starts.

Python only reads files of the format version it was written for (`HKDATA04`). Files of any other version are rejected.

## Inspect a recording

```
python inspect_data.py episode.bin              # summary + first frame
python inspect_data.py episode.bin --frame 150  # one frame
python inspect_data.py episode.bin --tail 5     # last 5 frames (--last = last one)
python visualizer_qt.py episode.bin             # GUI: arena view and timeline
```

In the visualizer, use ←/→ to step one frame, Shift+←/→ to step 10, Home/End to go to the first or last frame, Space to play or pause, and the mouse wheel to zoom.

## Build training data

```
python preprocess.py <recordings>/*.bin --out data/gruz_mother
```

All files must be of the same boss. By default only won fights are kept. The split into train and val is by fight, never by frame.

| Output | Contents |
|---|---|
| `train.npz`, `val.npz` | One row per decision step (every 4 ticks): inputs (`obs_knight`, `obs_boss`, `obs_fsm`), critic-only inputs (`obs_critic_extra`), labels (`label_held_frac`, `label_pressed`), plus hit/HP/episode arrays. Load with `np.load`. |
| `preprocessor.json` | Scaler, feature names and config. Live play needs it to process frames the same way. |

The `.npz` files can be rebuilt at any time; the `.bin` recordings are the only data that can't be regenerated. Settings such as decision interval, mirroring and validation fraction live in `PreprocessConfig` in `preprocess.py`.

Mirroring flips every training fight horizontally to double the data. It needs the boss's left/right FSM state pairs in `MIRROR_STATE_PAIRS` in `boss_states.py`. Only Gruz Mother has them so far.

## Train a BC policy

```
python train_bc.py --data data/gruz_mother --out runs/bc_gruz_01
```

The options are `--epochs` (100), `--batch-size` (256), `--lr` (3e-4), `--hidden` (256 256) and `--seed` (0). It uses the GPU when one is available.

| Output | Contents |
|---|---|
| `policy.pt` | Weights of the epoch with the lowest validation loss (the last epoch if `val.npz` is empty). |
| `preprocessor.json` | Copy of the one used for the data. Keep it with `policy.pt`. |
| `metrics.json` | Losses per epoch; per-button and per-axis metrics against a "most common choice" baseline. |

The policy outputs Jump, Attack and Dash as separate yes/no predictions. Horizontal movement is one of none/left/right, and vertical one of none/up/down. A button counts as held when it was held for at least half of the 4-tick window. CastFocus is not used.

To use a trained policy:

```python
import torch
from preprocess import Preprocessor
from train_bc import load_policy, policy_input, to_action_held

pre = Preprocessor.load("runs/bc_gruz_01/preprocessor.json")
policy = load_policy("runs/bc_gruz_01/policy.pt")
pre.start_episode(header, first_frame)            # once per fight
x = policy_input(pre.transform_frame(frame))      # every decision step
held = to_action_held(policy(torch.from_numpy(x)[None]))[0]  # ActionButtons bitmask
```

## Files

| File | Purpose |
|---|---|
| `protocol.py` | Binary format (must match `mods/CoreMod/Telemetry.cs`) and file reader |
| `boss_states.py` | Boss FSM state names (must match `mods/CoreMod/BossFsms.cs`) and mirror pairs |
| `preprocess.py` | Recordings → training arrays; live frame transform |
| `train_bc.py` | BC training and policy loading |
| `inspect_data.py`, `visualizer_qt.py` | Recording inspection |
