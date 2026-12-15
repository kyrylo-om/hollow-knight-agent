# agent

Python side of the project: inspect RecordMod recordings and turn them into training arrays, train a policy (behavioral cloning (BC), then PPO fine-tuning), and play it against the game live through TrainMod.

## Setup

Python 3.10+.

```
cd agent
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

`pip install -e .` installs the dependencies listed in `pyproject.toml` and makes `game`, `dataset`, `policy`, `bc` and `tools` importable from any folder (`-e`: edits to the code take effect without reinstalling). It also adds these commands, which work from any folder while the venv is active:

| Command | Runs |
|---|---|
| `hk-inspect` | `dataset/inspect.py` |
| `hk-preprocess` | `dataset/preprocess.py` |
| `hk-bc-train` | `bc/train.py` |
| `hk-ppo-train` | `ppo/train.py` |
| `hk-run` | `run.py` |
| `hk-viz` | `tools/visualizer.py` |
| `hk-viz-preprocessed` | `tools/visualizer_preprocessed.py` |

Each command takes `-h` for its options. Running a file directly (`python tools/visualizer.py`) also works after the install.

Files and folders in `data/` can be given by bare name: `--model false_knight1` means `data/models/false_knight1`, and `episode.bin` means `data/recordings/episode.bin` unless the current folder has that file. Anything with a `/` is a normal path. The lookup is in `paths.py`.

## Layout

| Folder | Contents |
|---|---|
| `agent/game/` | Talking to the game: binary format, boss FSM states, TCP client, gymnasium environment |
| `agent/dataset/` | Recordings → training arrays; recording inspection |
| `agent/policy/` | The policy, whichever stage trains it: network, action layout, model folders, `Actor` |
| `agent/bc/` | Behavioral cloning training |
| `agent/ppo/` | PPO fine-tuning against the game |
| `agent/run.py` | Plays any trained policy against the game |
| `agent/tools/` | Visualizers |
| `data/recordings/` | Raw `.bin` recordings (the only data that can't be regenerated) |
| `data/processed/<name>/` | `hk-preprocess` output |
| `data/models/<name>/` | Model folders: `hk-bc-train` and `hk-ppo-train` output |
| `data/runs/<model>/<date_time>/` | `hk-run` output: recorded evaluation fights |
| `data/runs/<model>/train/` | `hk-ppo-train` output: the training fights and logs |

`data/` is at the repository root. Only `data/README.md` and `data/models/` are tracked by git.

## Recordings

RecordMod writes one `.bin` file per fight to `Recordings/` in the game's save-data folder. On Linux that is `~/.config/unity3d/Team Cherry/Hollow Knight/Recordings`. RecordMod logs the exact path when it starts. Copy them to `data/recordings/`.

Python only reads files of the format version it was written for (`HKDATA05`). Files of any other version are rejected.

## Inspect a recording

```
hk-inspect episode.bin               # summary + first frame
hk-inspect episode.bin --frame 150   # one frame
hk-inspect episode.bin --tail 5      # last 5 frames (--last = last one)
hk-viz episode.bin                   # GUI: arena view and timeline
hk-viz-preprocessed episode.bin      # GUI: what the preprocessor makes of it (a data/processed/ name or .npz works too)
```

In the visualizer, use ←/→ to step one frame, Shift+←/→ to step 10, Home/End to go to the first or last frame, Space to play or pause, and the mouse wheel to zoom.

## Build training data

```
hk-preprocess 'episode_Gruz_Mother_*.bin' --out gruz_mother
```

This reads the matching files in `data/recordings/` and writes `data/processed/gruz_mother/`. Keep the quotes, so that the shell passes the pattern on instead of expanding it in the current folder. Files, folders and patterns with a path work too (`hk-preprocess some/folder/*.bin --out some/out`).

All files must be of the same boss. By default only won fights are kept. The split into train and val is by fight, never by frame.

| Output | Contents |
|---|---|
| `train.npz`, `val.npz` | One row per decision step (every 4 ticks): inputs (`obs_knight`, `obs_boss`, `obs_fsm`, and the entities as `obs_entities` with `entity_mask`: up to 16 per step, nearest to the Knight first), critic-only inputs (`obs_critic_extra`), labels (`label_held_frac`, `label_pressed`), plus hit/HP/episode arrays. Load with `np.load`. |
| `preprocessor.json` | Scaler, feature names and config. Live play needs it to process frames the same way. |

The `.npz` files can be rebuilt at any time; the `.bin` recordings are the only data that can't be regenerated. Settings such as decision interval, mirroring and validation fraction live in `PreprocessConfig` in `dataset/preprocess.py`.

Mirroring flips every training fight horizontally to double the data. It needs the boss's left/right FSM state pairs in `MIRROR_STATE_PAIRS` in `game/boss_states.py` (currently defined for Gruz Mother, False Knight, Soul Master, and Pure Vessel).

## Train a BC policy

```
hk-bc-train --data gruz_mother --out bc_gruz_01
```

This reads `data/processed/gruz_mother/` and writes `data/models/bc_gruz_01/`.

The options are `--epochs` (100), `--batch-size` (256), `--lr` (3e-4), `--hidden` (256 256), `--entity-hidden` (64 64) and `--seed` (0). It uses the GPU when one is available.

It writes a model folder (see [Policies and model folders](#policies-and-model-folders)):

| Output | Contents |
|---|---|
| `policy.pt` | Weights of the epoch with the lowest validation loss (the last epoch if `val.npz` is empty), and the network's size. |
| `preprocessor.json` | Copy of the one used for the data. Keep it with `policy.pt`. |
| `metrics.json` | Losses per epoch; per-button and per-axis metrics against a "most common choice" baseline. |

Labels describe the K ticks after the observed frame (frames t+1..t+K): frame t's own input was read before frame t was captured, and live, the first action sent after frame t drives tick t+1.

The policy outputs Jump, Attack, Dash and QuickCast as separate yes/no predictions. Horizontal movement is one of none/left/right, and vertical one of none/up/down. A button counts as held when it was held for at least half of the 4-tick window; QuickCast counts when it was pressed at all in the window. Focus is not used.

## Fine-tune with PPO

```
hk-ppo-train --bc bc_fk --out ppo_fk               # data/models/bc_fk -> data/models/ppo_fk
hk-ppo-train --out ppo_fk --resume                  # continue it
```

It plays the BC policy's boss through TrainMod (as `hk-run` does: start the game, load a save, turn rendering off with 0) and fine-tunes the policy with PPO. Each iteration plays whole fights with sampled actions until it has `--steps-per-iter` decisions, then updates:

- **Critic:** a separate network on the policy's input plus `obs_critic_extra` (HP fractions). It starts untrained, so the first `--critic-warmup` iterations train only the critic and leave the actor as BC made it.
- **Actor:** clipped PPO plus `--kl-bc` times the KL divergence from the BC policy, which keeps it from drifting far from the demonstrations.
- **Reward:** the environment's (boss damage dealt minus `--hit-penalty` times masks lost, see below) plus `--win-bonus` on the last step of a won fight. A fight cut off after `--max-seconds` is bootstrapped from the critic, not counted as ended.

| Option | Default | |
|---|---|---|
| `--steps-per-iter` | 4096 | Decisions per iteration (about 6 fights) |
| `--epochs`, `--minibatch` | 4, 512 | PPO passes over each iteration's decisions |
| `--lr-actor`, `--lr-critic` | 2e-5, 3e-4 | |
| `--clip` | 0.1 | PPO ratio clip |
| `--critic-warmup` | 5 | Iterations that train only the critic |
| `--kl-bc` | 0.05 | Weight of the KL to the BC policy |
| `--gamma`, `--gae-lambda` | 0.99, 0.95 | |
| `--win-bonus` | 1.0 | |
| `--hit-penalty` | 1.0 | Weight of masks lost in the reward; raise it to make dodging pay |
| `--max-seconds` | 120 | Game time before a fight is cut off |
| `--save-every` | 25 | Iterations between actor snapshots |

It runs until Ctrl+C, which finishes the current fight, updates on the iteration's fights so far, saves and stops (a second Ctrl+C stops at once). `--resume` continues from the last saved iteration with the settings in `config.json`; only `--host` and `--port` come from the command line. A fight lost to a dropped connection is discarded, and the script reconnects. Without `--resume` it refuses an `--out` that already holds a run, and a `data/runs/<out name>/train/` left from an earlier one.

The model goes to `--out`, a model folder: `hk-run --model ppo_fk` plays the latest policy, and `hk-run --model ppo_fk/checkpoints/ppo_fk_it0100` a snapshot.

| Model output (`data/models/ppo_fk/`) | Contents |
|---|---|
| `policy.pt`, `preprocessor.json` | Latest actor; the BC model's `preprocessor.json`, unchanged |
| `checkpoints/<out>_itNNNN/` | Actor snapshot every `--save-every` iterations, a model folder each |
| `ppo_state.pt` | Actor, critic, optimizers, counters and RNG states, for `--resume` |

The record of the run goes to `data/runs/<out name>/train/`, next to `hk-run`'s evaluations of the model:

| Run output (`data/runs/ppo_fk/train/`) | Contents |
|---|---|
| `config.json` | Settings, BC model, boss, game clock, git commit, start time, and one entry per `--resume` |
| `fights.csv` | One row per training fight: `run.py`'s columns (below) plus `iteration`, `total_steps` (decisions so far), `wall_hours` and `return` (summed reward). These fights use sampled actions. |
| `updates.csv` | One row per iteration: `actor_frozen` (critic warm-up), `policy_loss`, `value_loss`, `entropy`, `kl_bc` (KL from the BC policy after the update), `approx_kl` (from before the update), `clip_frac`, `explained_variance` (of the returns by the critic), `steps_per_sec`, `update_seconds` |
| `fights/NNNNN.bin` | Every tick of every training fight in RecordMod's format |

An iteration's fights and rows are written only once its update is done, so a stopped run leaves no half iteration.

## Policies and model folders

There is one policy network (`policy/model.py`). BC trains it from demonstrations, and PPO fine-tunes the same network, so everything except training is shared:

| File | Shared part |
|---|---|
| `policy/model.py` | The network and its input (`obs_knight`, `obs_boss`, `obs_fsm`, plus the entities through a DeepSets encoder with max and mean pooling; `obs_critic_extra` is for the critic only) |
| `policy/actions.py` | Output layout, greedy and sampled decoding, and the button timing per step |
| `policy/checkpoint.py` | Model folders: `save_policy`, `load_policy`, `load_preprocessor` |
| `policy/actor.py` | `Actor`: turns a fight's frames into per-tick button masks |

A model folder holds `policy.pt` and `preprocessor.json`. A training stage may add its own files next to them (PPO's critic and optimizer state); readers of the policy ignore them. A stage that continues from another model, as PPO does from BC, copies that model's `preprocessor.json` unchanged: refitting the scaler would shift every input the policy learned on.

Every loop that plays fights goes through `Actor`, so evaluation and training use the same features, decision interval and button timing:

```python
from paths import MODELS_DIR
from policy.actor import Actor

actor = Actor.load(MODELS_DIR / "bc_gruz_01")    # sample=True draws buttons from the probabilities
actor.start_episode(header, first_frame)         # once per fight
masks = actor.act(frames)                        # every step: frames since the last decision -> K button masks
```

## Play against the game

TrainMod listens on 127.0.0.1:11451. Give each game instance its own port with `--hk-port N` on the game's command line or the `HK_AGENT_PORT` environment variable. Keep CoreMod's "Fixed clock" on (the default): the game then waits for the agent without losing game time.

```
hk-run --model bc_gruz_01 --episodes 20            # most likely actions
hk-run --model bc_gruz_01 --episodes 20 --sample   # sampled actions
```

It works on any model folder, whichever stage trained it. It enters the policy's boss (`--boss`, `--difficulty` to change), plays `--episodes` fights back to back (cut off after `--max-seconds`, 300) and prints the win rate, hits taken and fight length. Attack and dash are pressed for the first 2 ticks of each 4-tick step and released after, so a policy that keeps choosing attack swings every step.

It also records every fight to `data/runs/<model name>/<date_time>/`. It only records: statistics and plots are made from these files later.

| Output | Contents |
|---|---|
| `config.json` | Command-line options, boss, decision interval, the policy's output columns, the game's clock settings, git commit, start time |
| `fights.csv` | One row per fight: `outcome` (`BOSS_DEFEATED`, `KNIGHT_DIED`, or `ABORTED` when cut off), `seconds` (game time), `steps`, `hits_taken`, `hits_landed` (ticks on which HP dropped), `boss_damage`, `held_mismatches` (should be 0) |
| `fights/NNN.bin` | Every tick of the fight in RecordMod's format: `dataset.inspect` and the visualizer open it |
| `fights/NNN_decisions.npz` | One row per decision: `frame_id` it was made on, `held` (ActionButtons mask chosen), and the policy's probabilities `buttons` (N, 3) and `horizontal`, `vertical` (N, 3 each), with column names in `config.json` `outputs` |

A fight stopped with Ctrl+C is not recorded.

For other agents, `game.env.HollowKnightEnv` is a gymnasium environment:

```python
from game.env import HollowKnightEnv
from game.protocol import ActionButtons

env = HollowKnightEnv(boss_id=4)                 # 4 = False Knight; None waits for a fight entered by hand
frames, info = env.reset()                       # [first frame], {"header", "episode"}
frames, reward, terminated, truncated, info = env.step([ActionButtons.ATTACK, ActionButtons.ATTACK, 0, 0])
```

An action is one button mask per tick, and the step returns the frames of those ticks (fewer when the fight ends during it). Reward is boss damage dealt over the boss's starting HP minus `hit_penalty` (1 by default) times masks lost over max health, counted tick by tick. `terminated` means a death or a win; `truncated` means the fight was aborted or hit `max_steps`. The client warns when the game reads other buttons than the ones sent (`info["held_mismatches"]`), for example when a key is held on the keyboard.

### Protocol

Every message is `[u8 type][u32 payload length][payload]`, little-endian. The game side is `mods/TrainMod/AgentSession.cs`, the client `game/client.py`.

| Type | Direction | Payload |
|---|---|---|
| 1 `Hello` | both, on connect | u16 protocol version, u8 fixed clock on, u8 reserved, u64 data format magic, f32 fixed_dt |
| 2 `EpisodeStart` | game → agent | u32 episode, `EpisodeFileHeader` |
| 3 `Frames` | game → agent | u32 seq, u32 episode, u8 n, n × (`FrameDataHeader` + its entities) |
| 4 `EpisodeEnd` | game → agent | u32 episode, u8 `EpisodeStatus` |
| 5 `Error` | game → agent | u32 seq, u8 code, UTF-8 text |
| 6 `ResetBlocked` | game → agent | u32 seq of the `Reset`, UTF-8 reason |
| 16 `Step` | agent → game | u32 seq, u8 n (1..255), n button masks |
| 17 `Reset` | agent → game | u32 seq, u8 boss id, u8 difficulty |

- **Handshake:** the game sends `Hello` on connect, and the agent answers with its own. A different protocol version or data format gets `Error` and a disconnect.
- **Reset** enters the boss (after a death or a win, once the game is back in the Hall of Gods). A fight still running ends with `EpisodeEnd` `Aborted`. The reply is `EpisodeStart`, then `Frames` with the reset's seq and the fight's first frame.
- **ResetBlocked:** a reset also waits while the knight isn't free: on a bench or with the game paused (reported at once), or with the game not in play or the knight getting up in the Hall of Gods after a fight (reported after 3 s of game time, since these come and go in normal play; the game presses the button to get up for the agent). The reason is sent once; the reset starts as soon as the knight is free.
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
| `ppo/train.py` | PPO fine-tuning |
| `run.py` | Plays any trained policy against the game and reports the win rate |
| `paths.py` | Locations in `data/`, and the lookup of bare names on the command line |
| `pyproject.toml` | Package definition and the `hk-*` commands |
| `tools/visualizer.py` | Recording GUI: arena view and timeline |
| `tools/visualizer_preprocessed.py` | GUI for preprocessed data |
