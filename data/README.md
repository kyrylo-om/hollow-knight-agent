# Data

All data in this project was produced by us, there is no external dataset. Only this README and trained checkpoints in `data/models/` are tracked by git. Raw recordings, processed arrays, and run logs in `data/` are ignored (see `.gitignore`), so they are not in the repository.

| Folder | Contents | Made by |
|---|---|---|
| `recordings/` | Human gameplay recordings, one `.bin` file per boss fight | RecordMod (`mods/RecordMod/`) |
| `processed/<name>/` | Training arrays built from the recordings | `hk-preprocess` |
| `models/<name>/` | Trained policies | `hk-bc-train`, `hk-ppo-train` |
| `runs/<model>/<date_time>/` | Evaluation fights played by a trained policy | `hk-run` |
| `runs/<model>/train/` | PPO training fights and logs | `hk-ppo-train` |

Commands and file formats are described in `agent/README.md`.

## How the recordings were collected

A team member played boss fights in Hollow Knight with our RecordMod installed. RecordMod is built on the community Hollow Knight Modding API. On every physics tick (50 per second), it saves the game state and the buttons the player held:

- knight: position, velocity, health, soul, cooldowns, state flags
- boss: position, velocity, HP, current attack (state of the boss's state machine)
- hazards and projectiles: position, velocity, size
- buttons pressed and held on that tick

The files contain only these numbers. There are no screenshots, no audio, and no game files.

The format (`HKDATA05`) is defined in `mods/CoreMod/Telemetry.cs` and read by `agent/game/protocol.py`.

## Volume

| | |
|---|---|
| Boss | False Knight, Attuned (normal) difficulty |
| Loadout | Fixed: nail damage 21, 9 masks of health |
| Fights | 96, all won by the player, recorded on 2026-12-09 |
| Play time | 51 min, 153,596 ticks |
| Fight length | 32.0 s on average (21.5 to 48.6 s) |
| Hits taken by the player | 0.52 per fight on average; 62 of 96 fights without a hit |
| Size | 17 MB |

## Training and validation split

`processed/false_knight/` splits the recordings by fight, never by tick, so no fight appears in both parts (80/20, seed 0):

| Part | Fights | Decision steps (one every 4 ticks) |
|---|---|---|
| Train | 77, plus their 77 left-right mirrored copies | 61,470 |
| Validation | 19 | 7,699 |

There is no separate test set of recordings. A trained policy is tested by playing new fights in the game, and those fights are saved in `runs/`.

## Licence and terms of use

The recordings are the team's own work. They contain no assets from the game (graphics, audio or code), only numbers measured during our play. Hollow Knight is a commercial game by Team Cherry: recording new data or running the agent requires a legally owned copy of the game.

## Personal data

There is none. The recordings contain no names, accounts or information about the computer. File names contain only the boss name and the date and time of the fight.

## Scraping, secrets and risks

- **Scraping:** none. Nothing was collected from the internet.
- **Secrets:** none. The agent talks to the game over a local connection (127.0.0.1) and uses no API keys or accounts.
- **Risks of use:** none known. The agent plays a single-player game on the local machine.
