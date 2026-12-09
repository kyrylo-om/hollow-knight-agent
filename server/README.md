# server

Python tools for RecordMod recordings (inspect them, turn them into training arrays, train a behavioral cloning (BC) policy) and for playing against the game live through TrainMod.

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

Labels describe the K ticks after the observed frame (frames t+1..t+K): frame t's own input was read before frame t was captured, and live, the first action sent after frame t drives tick t+1.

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

## Play against the game

TrainMod listens on 127.0.0.1:11451. Give each game instance its own port with `--hk-port N` on the game's command line or the `HK_AGENT_PORT` environment variable. Keep CoreMod's "Fixed clock" on (the default): the game then waits for the agent without losing game time.

```
python run_bc.py --run runs/bc_gruz_01 --episodes 20            # most likely actions
python run_bc.py --run runs/bc_gruz_01 --episodes 20 --sample   # sampled actions
```

It enters the policy's boss (`--boss`, `--difficulty` to change), plays `--episodes` fights back to back (cut off after `--max-seconds`, 300) and prints the win rate, damage taken and fight length. Attack and dash are pressed for the first 2 ticks of each 4-tick step and released after, so a policy that keeps choosing attack swings every step.

For other agents, `hk_env.HollowKnightEnv` is a gymnasium environment:

```python
from hk_env import HollowKnightEnv
from protocol import ActionButtons

env = HollowKnightEnv(boss_id=4)                 # 4 = False Knight; None waits for a fight entered by hand
frames, info = env.reset()                       # [first frame], {"header", "episode"}
frames, reward, terminated, truncated, info = env.step([ActionButtons.ATTACK, ActionButtons.ATTACK, 0, 0])
```

An action is one button mask per tick, and the step returns the frames of those ticks (fewer when the fight ends during it). Reward is boss damage dealt over the boss's starting HP minus masks lost over max health, counted tick by tick. `terminated` means a death or a win; `truncated` means the fight was aborted or hit `max_steps`. The client warns when the game reads other buttons than the ones sent (`info["held_mismatches"]`), for example when a key is held on the keyboard.

### Protocol

Every message is `[u8 type][u32 payload length][payload]`, little-endian. The game side is `mods/TrainMod/AgentSession.cs`, the client `tcp_client.py`.

| Type | Direction | Payload |
|---|---|---|
| 1 `Hello` | both, on connect | u16 protocol version, u8 fixed clock on, u8 reserved, u64 data format magic, f32 fixed_dt |
| 2 `EpisodeStart` | game → agent | u32 episode, `EpisodeFileHeader` |
| 3 `Frames` | game → agent | u32 seq, u32 episode, u8 n, n × (`FrameDataHeader` + its entities) |
| 4 `EpisodeEnd` | game → agent | u32 episode, u8 `EpisodeStatus` |
| 5 `Error` | game → agent | u32 seq, u8 code, UTF-8 text |
| 16 `Step` | agent → game | u32 seq, u8 n (1..255), n button masks |
| 17 `Reset` | agent → game | u32 seq, u8 boss id, u8 difficulty |

- **Handshake:** the game sends `Hello` on connect, and the agent answers with its own. A different protocol version or data format gets `Error` and a disconnect.
- **Reset** enters the boss (after a death or a win, once the game is back in the Hall of Gods). A fight still running ends with `EpisodeEnd` `Aborted`. The reply is `EpisodeStart`, then `Frames` with the reset's seq and the fight's first frame.
- **Step** applies mask i on tick i and replies with `Frames` holding those ticks, in order. If the fight ends during the step, the reply stops at the last frame and `EpisodeEnd` follows.
- **Waiting:** after each reply in a fight, the game blocks until the next `Step` or `Reset`. There is no timeout; closing the socket hands control back to the player.
- **Fights entered by hand** while an agent is connected also belong to the agent: `EpisodeStart`, then `Frames` with seq 0.
- **Error codes:** 1 bad message (the game disconnects), 2 version mismatch (disconnects), 3 unknown boss, 4 `Step` with no fight running.

## Files

| File | Purpose |
|---|---|
| `protocol.py` | Binary format (must match `mods/CoreMod/Telemetry.cs`), file reader, agent protocol messages (must match `mods/TrainMod/Messages.cs`) |
| `boss_states.py` | Boss FSM state names (must match `mods/CoreMod/BossFsms.cs`) and mirror pairs |
| `preprocess.py` | Recordings → training arrays; live frame transform |
| `train_bc.py` | BC training and policy loading |
| `tcp_client.py` | Client for TrainMod's agent protocol |
| `hk_env.py` | Gymnasium environment over the client |
| `run_bc.py` | Plays a BC policy against the game and reports the win rate |
| `inspect_data.py`, `visualizer_qt.py` | Recording inspection |
