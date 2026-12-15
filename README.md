# Hollow Knight Agent

An agent that learns to fight Hollow Knight bosses from game state rather than pixels. Three C# mods built on top of the [Hollow Knight Modding API](https://github.com/hk-modding/api) extract telemetry and inject button presses, and a python package in `agent/` trains policies with behavioral cloning (BC) followed by PPO fine-tuning against the live game.

## Layout

| Path | Contents | Docs |
|---|---|---|
| `mods/CoreMod/` | Per-tick telemetry (knight, boss, FSM states, dynamic entities), fixed game clock, boss entry and restarts | [`mods/README.md`](mods/README.md) |
| `mods/RecordMod/` | Records human boss fights to `.bin` files (`HKDATA05`) for BC pretraining | [`mods/README.md`](mods/README.md) |
| `mods/TrainMod/` | Local TCP server that streams frames to Python, injects returned button masks, and toggles rendering (`0`) and frame cap (`9`) | [`mods/README.md`](mods/README.md) |
| `agent/` | Python package: preprocessing, BC training, PPO fine-tuning, live evaluation, and recording visualizers | [`agent/README.md`](agent/README.md) |
| `data/` | Dataset description (`data/README.md`) and tracked trained models (`data/models/`), local recordings, processed arrays, and run logs live here | [`data/README.md`](data/README.md) |

## Architecture and pipeline

```
Human play (Hall of Gods)
  -> CoreMod + RecordMod -> data/recordings/*.bin (50 Hz telemetry, HKDATA05)
  -> hk-preprocess       -> data/processed/<boss>/ (train.npz, val.npz, preprocessor.json)
  -> hk-bc-train         -> data/models/<bc_model>/ (policy.pt, preprocessor.json)
  -> hk-ppo-train        -> live lockstep TCP with CoreMod + TrainMod -> data/models/<ppo_model>/
  -> hk-run              -> evaluation fights and win-rate logs in data/runs/
```

The agent makes one decision every 4 physics ticks (12.5 Hz at Hollow Knight's 50 Hz fixed clock). Each decision takes:

- `obs_knight`: distances to arena walls and floor, velocity, nail and shadow-dash cooldowns, invulnerability remaining, movement/combat flags, and facing relative to the boss.
- `obs_boss`: relative position `(dx, dy)`, collider gaps `(gap_x, gap_y)`, velocity, time in the current FSM state, invulnerability, and facing relative to the knight.
- `obs_fsm`: one-hot encoding of the boss's active PlayMaker FSM state.
- `obs_entities` and `entity_mask`: up to 16 active projectiles, hazards, shockwaves, and telegraphed attacks, encoded with a DeepSets network (per-entity MLP followed by mean and max pooling).
- `obs_critic_extra`: knight and boss HP fractions, used only by the PPO critic and never passed to the policy.

The policy outputs independent binary predictions for Jump, Attack, Dash, and QuickCast, plus 3-way choices for horizontal (`none / left / right`) and vertical (`none / up / down`) movement.

Training runs in two stages:

1. Behavioral cloning (`hk-bc-train`) trains the policy on human demonstrations, split 80/20 by fight with horizontal mirror augmentation on the training split.
2. PPO fine-tuning (`hk-ppo-train`) plays the boss live over TCP through `TrainMod`, using critic warm-up, GAE, and a KL penalty toward the BC policy (`--kl-bc`) to keep the actor from drifting away from the demonstrations.

## Trained models

Pre-trained model folders are tracked in `data/models/` and can be run directly with `hk-run`:

- `false_knight` (BC) and `false_knight_ppo` (PPO)
- `pure_vessel1`, `pure_vessel2` (BC), and `pure_vessel_ppo` (PPO)

## Setup and running

Requirements: a legally owned copy of Hollow Knight (1.5+) with the [Modding API](https://github.com/hk-modding/api) installed (for example via [Lumafly](https://github.com/TheMulhima/Lumafly)), .NET SDK 9.0.200+, and Python 3.10+.

### 1. Build and install the mods

Create `mods/Directory.Build.props` pointing to the game's `Managed` folder (see [`mods/README.md`](mods/README.md#setup)), then build from `mods/`:

```bash
cd mods
dotnet build Mods.slnx
```

Start Hollow Knight and load a save with Hall of Gods unlocked. Turn off `RecordMod` in Options → Mods when not recording, and leave `CoreMod`'s Fixed clock enabled. Press `0` to toggle rendering off or `9` to uncap the frame rate during training or evaluation.

### 2. Install the Python package

```bash
cd agent
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Play a trained model against the game

With Hollow Knight running and a save loaded:

```bash
hk-run --model false_knight_ppo --episodes 20
```

### 4. Train from recordings

Copy `.bin` files from the game's `Recordings/` folder into `data/recordings/`, then run:

```bash
hk-inspect episode_False_Knight_*.bin
hk-viz episode_False_Knight_*.bin
hk-preprocess 'episode_False_Knight_*.bin' --out false_knight
hk-bc-train --data false_knight --out bc_fk
hk-ppo-train --bc bc_fk --out ppo_fk
```

Command options, the TCP protocol, and file formats are documented in [`agent/README.md`](agent/README.md), [`mods/README.md`](mods/README.md), and [`data/README.md`](data/README.md).

## Tests

Unit tests in `agent/tests/` cover binary protocol serialization, preprocessing (horizontal mirroring, fight-level splits, and offline-vs-live transform parity), and policy invariants (DeepSets permutation invariance, entity masking, action decoding, and checkpointing). Run them from `agent/` with the virtual environment active:

```bash
python -m unittest discover -s tests -v
```

## AI usage

AI coding assistants were used during development:

- Antigravity (Gemini): used for C# mod implementation and debugging (`CoreMod` telemetry and entity collection, boss-specific handling, input latching, `RecordMod` file writer, initial `TrainMod` TCP server and input injection), the PySide6 visualizers.

All generated code was reviewed, built, and tested by the team against live gameplay recordings, visualizers, and training/evaluation runs. All human demonstration recordings were played manually by the team.

## Contribution statement

- Adam Rudko - C# mods: telemetry pipeline, boss entry and restarts, headless rendering toggle, binary telemetry schema, buffered `RecordMod` file writer, data collection handling, TCP server, and `InputInjector`. Python server: binary protocol reader, CLI frame inspector, and PySide6 (Qt 6) visualizers. False Knight gameplay recordings.
- Kyrylo Omelianchuk - C# mods: initial mod structure, mod toggles and settings, `BossRegistry` and full boss FSM mappings, fixed game clock and frame-cap toggle, entity collection rework, quick-cast recording `TrainMod` agent session protocol, and episode resets. Python agent: `agent/` package structure, preprocessing pipeline with horizontal mirroring and entity encoding, DeepSets + MLP policy network, behavioral cloning, PPO fine-tuning, Gymnasium environment, live evaluation runner. Trained and evaluated the False Knight and Pure Vessel models.
