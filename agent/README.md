# agent

Python side of the project: inspect RecordMod recordings and turn them into training arrays, train a policy (behavioral cloning (BC) now, PPO fine-tuning later), and play it against the game live through TrainMod.

## Setup

Python 3.10+.

```
cd agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below run from `agent/` with `python -m`, so that `game`, `dataset`, `policy`, `bc` and `tools` import each other. Running a file by path (`python bc/train.py`) fails on those imports.

## Layout

| Folder | Contents |
|---|---|
| `agent/game/` | Talking to the game: binary format, boss FSM states, TCP client, gymnasium environment |
| `agent/dataset/` | Recordings → training arrays; recording inspection |
| `agent/policy/` | The policy, whichever stage trains it: network, action layout, model folders, `Actor` |
| `agent/bc/` | Behavioral cloning training |
| `agent/run.py` | Plays any trained policy against the game |
| `agent/tools/` | Visualizers and debugging probes |
| `data/recordings/` | Raw `.bin` recordings (the only data that can't be regenerated) |
| `data/processed/<name>/` | `dataset.preprocess` output |
| `data/models/<name>/` | Model folders: `bc.train` output (later also PPO's) |
| `data/runs/<model>/<date_time>/` | `run` output: recorded evaluation fights |

`data/` is at the repository root and is not tracked by git, except `data/README.md`, which describes the data.

## Recordings

RecordMod writes one `.bin` file per fight to `Recordings/` in the game's save-data folder. On Linux that is `~/.config/unity3d/Team Cherry/Hollow Knight/Recordings`. RecordMod logs the exact path when it starts. Copy them to `data/recordings/`.

Python only reads files of the format version it was written for (`HKDATA04`). Files of any other version are rejected.

## Inspect a recording

```
python -m dataset.inspect episode.bin              # summary + first frame
python -m dataset.inspect episode.bin --frame 150  # one frame
python -m dataset.inspect episode.bin --tail 5     # last 5 frames (--last = last one)
python -m tools.visualizer episode.bin             # GUI: arena view and timeline
python -m tools.visualizer_preprocessed episode.bin  # GUI: what the preprocessor makes of it (.npz works too)
```

In the visualizer, use ←/→ to step one frame, Shift+←/→ to step 10, Home/End to go to the first or last frame, Space to play or pause, and the mouse wheel to zoom.

## Build training data

```
python -m dataset.preprocess ../data/recordings/*.bin --out ../data/processed/gruz_mother
```

All files must be of the same boss. By default only won fights are kept. The split into train and val is by fight, never by frame.

| Output | Contents |
|---|---|
| `train.npz`, `val.npz` | One row per decision step (every 4 ticks): inputs (`obs_knight`, `obs_boss`, `obs_fsm`), critic-only inputs (`obs_critic_extra`), labels (`label_held_frac`, `label_pressed`), plus hit/HP/episode arrays. Load with `np.load`. |
| `preprocessor.json` | Scaler, feature names and config. Live play needs it to process frames the same way. |

The `.npz` files can be rebuilt at any time; the `.bin` recordings are the only data that can't be regenerated. Settings such as decision interval, mirroring and validation fraction live in `PreprocessConfig` in `dataset/preprocess.py`.

Mirroring flips every training fight horizontally to double the data. It needs the boss's left/right FSM state pairs in `MIRROR_STATE_PAIRS` in `game/boss_states.py`. Only Gruz Mother has them so far.

## Train a BC policy

```
python -m bc.train --data ../data/processed/gruz_mother --out ../data/models/bc_gruz_01
```

The options are `--epochs` (100), `--batch-size` (256), `--lr` (3e-4), `--hidden` (256 256) and `--seed` (0). It uses the GPU when one is available.

It writes a model folder (see [Policies and model folders](#policies-and-model-folders)):

| Output | Contents |
|---|---|
| `policy.pt` | Weights of the epoch with the lowest validation loss (the last epoch if `val.npz` is empty), and the network's size. |
| `preprocessor.json` | Copy of the one used for the data. Keep it with `policy.pt`. |
| `metrics.json` | Losses per epoch; per-button and per-axis metrics against a "most common choice" baseline. |

Labels describe the K ticks after the observed frame (frames t+1..t+K): frame t's own input was read before frame t was captured, and live, the first action sent after frame t drives tick t+1.

The policy outputs Jump, Attack and Dash as separate yes/no predictions. Horizontal movement is one of none/left/right, and vertical one of none/up/down. A button counts as held when it was held for at least half of the 4-tick window. CastFocus is not used.

## Policies and model folders

There is one policy network (`policy/model.py`). BC trains it from demonstrations, and PPO will fine-tune the same network, so everything except training is shared:

| File | Shared part |
|---|---|
| `policy/model.py` | The network and its input (`obs_knight`, `obs_boss`, `obs_fsm`; `obs_critic_extra` is for the critic only) |
| `policy/actions.py` | Output layout, greedy and sampled decoding, and the button timing per step |
| `policy/checkpoint.py` | Model folders: `save_policy`, `load_policy`, `load_preprocessor` |
| `policy/actor.py` | `Actor`: turns a fight's frames into per-tick button masks |

A model folder holds `policy.pt` and `preprocessor.json`. A training stage may add its own files next to them (PPO's critic and optimizer state); readers of the policy ignore them. A stage that continues from another model, as PPO will from BC, copies that model's `preprocessor.json` unchanged: refitting the scaler would shift every input the policy learned on.

Every loop that plays fights goes through `Actor`, so evaluation and training use the same features, decision interval and button timing:

```python
from policy.actor import Actor

actor = Actor.load("../data/models/bc_gruz_01")  # sample=True draws buttons from the probabilities
actor.start_episode(header, first_frame)         # once per fight
masks = actor.act(frames)                        # every step: frames since the last decision -> K button masks
```

## Play against the game

TrainMod listens on 127.0.0.1:11451. Give each game instance its own port with `--hk-port N` on the game's command line or the `HK_AGENT_PORT` environment variable. Keep CoreMod's "Fixed clock" on (the default): the game then waits for the agent without losing game time.

```
python -m run --model ../data/models/bc_gruz_01 --episodes 20            # most likely actions
python -m run --model ../data/models/bc_gruz_01 --episodes 20 --sample   # sampled actions
```

It works on any model folder, whichever stage trained it. It enters the policy's boss (`--boss`, `--difficulty` to change), plays `--episodes` fights back to back (cut off after `--max-seconds`, 300) and prints the win rate, hits taken and fight length. Attack and dash are pressed for the first 2 ticks of each 4-tick step and released after, so a policy that keeps choosing attack swings every step.

It also records every fight to `data/runs/<model name>/<date_time>/`. It only records: statistics and plots are made from these files later.

| Output | Contents |
|---|---|
| `config.json` | Command-line options, boss, decision interval, the policy's output columns, the game's clock settings, git commit, start time |
| `fights.csv` | One row per fight: `outcome` (`BOSS_DEFEATED`, `KNIGHT_DIED`, or `ABORTED` when cut off), `seconds` (game time), `steps`, `hits_taken`, `hits_landed` (ticks on which HP dropped), `boss_damage`, `held_mismatches` (should be 0) |
| `fights/NNN.bin` | Every tick of the fight in RecordMod's format: `dataset.inspect` and the visualizer open it |
| `fights/NNN.npz` | One row per decision: `frame_id` it was made on, `held` (ActionButtons mask chosen), and the policy's probabilities `buttons` (N, 3) and `horizontal`, `vertical` (N, 3 each), with column names in `config.json` `outputs` |

A fight stopped with Ctrl+C is not recorded.

For other agents, `game.env.HollowKnightEnv` is a gymnasium environment:

```python
from game.env import HollowKnightEnv
from game.protocol import ActionButtons

env = HollowKnightEnv(boss_id=4)                 # 4 = False Knight; None waits for a fight entered by hand
frames, info = env.reset()                       # [first frame], {"header", "episode"}
frames, reward, terminated, truncated, info = env.step([ActionButtons.ATTACK, ActionButtons.ATTACK, 0, 0])
```

An action is one button mask per tick, and the step returns the frames of those ticks (fewer when the fight ends during it). Reward is boss damage dealt over the boss's starting HP minus masks lost over max health, counted tick by tick. `terminated` means a death or a win; `truncated` means the fight was aborted or hit `max_steps`. The client warns when the game reads other buttons than the ones sent (`info["held_mismatches"]`), for example when a key is held on the keyboard.

### Protocol

Every message is `[u8 type][u32 payload length][payload]`, little-endian. The game side is `mods/TrainMod/AgentSession.cs`, the client `game/client.py`.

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
| `game/protocol.py` | Binary format (must match `mods/CoreMod/Telemetry.cs`), file reader and writer, agent protocol messages (must match `mods/TrainMod/Messages.cs`) |
| `game/boss_states.py` | Boss FSM state names (must match `mods/CoreMod/BossFsms.cs`) and mirror pairs |
| `game/client.py` | Client for TrainMod's agent protocol |
| `game/env.py` | Gymnasium environment over the client |
| `dataset/preprocess.py` | Recordings → training arrays; live frame transform |
| `dataset/inspect.py` | Recording inspection on the command line |
| `policy/model.py` | Policy network and its input |
| `policy/actions.py` | Policy output layout, decoding, per-tick button masks |
| `policy/checkpoint.py` | Model folders: saving and loading a policy |
| `policy/actor.py` | Plays a policy: frames in, button masks out |
| `bc/train.py` | BC training |
| `run.py` | Plays any trained policy against the game and reports the win rate |
| `tools/visualizer.py` | Recording GUI: arena view and timeline |
| `tools/visualizer_preprocessed.py` | GUI for preprocessed data |
| `tools/test_agent.py` | Scripted button sequence over the agent protocol |
| `tools/clock_probe.py` | Measures TrainMod's game speed and whether injected buttons work |
