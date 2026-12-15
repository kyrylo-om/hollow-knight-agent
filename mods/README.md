# Mods

Three mods for the [Hollow Knight Modding API](https://github.com/hk-modding/api) that connect the game to the Python agent in `agent/`.

| Mod | Needs | What it does |
|---|---|---|
| `CoreMod` | Modding API | Reads the game state during boss fights and hands it to the other mods. Fixed game clock, boss entering and restarting. |
| `RecordMod` | CoreMod | Saves every boss fight to a `.bin` file: the training data for behavioral cloning. |
| `TrainMod` | CoreMod | TCP server the agent connects to. The agent sends button presses, the game answers with frames. |

## CoreMod

Reads the knight, the boss and projectiles on every tick of a Hall of Gods boss fight and passes them to RecordMod and TrainMod.

Its page in Options → Mods has two settings:

- **Fixed clock** (on by default): game time no longer depends on the wall clock, so the game plays the same when it waits for the agent or runs without rendering. Keep it on.
- **Logging**: writes every tick to `ModLog.txt`.

Entering and restarting bosses is adapted from [Easier-Pantheon-Practice](https://github.com/TheMulhima/Easier-Pantheon-Practice) (AGPL-3.0, see `CoreMod/LICENSE`).

## RecordMod

Saves every boss fight to a `.bin` file in `Recordings/` in the game's save-data folder (see [Files](#files)). To record, load a save and challenge a boss at its statue in the Hall of Gods. Copy the files to `data/recordings/` for training.

It records every boss fight while enabled, the agent's too: turn it off in Options → Mods when you aren't recording.

## TrainMod

Lets the agent play: it enters the boss the agent asks for and presses the agent's buttons. Load a save, then start the agent from `agent/` (for example `hk-run --model <name>`, see `agent/README.md`).

It listens on `127.0.0.1:11451`. To run several games at once, give each its own port with `--hk-port N` in the game's launch options or the `HK_AGENT_PORT` environment variable.

## Shortcuts

| Key | Mod | Action |
|---|---|---|
| 5 | CoreMod | Restart the current boss fight |
| 0 | TrainMod | Turn rendering on/off (faster fights) |
| 9 | TrainMod | Turn the frame cap on/off (faster than real time with rendering on) |
| 6 | TrainMod | Write the agent connection status to `ModLog.txt` |

## Setup

1. Install the Modding API, for example with [Lumafly](https://github.com/TheMulhima/Lumafly).
2. Install the [.NET SDK](https://dotnet.microsoft.com/download), 9.0.200 or newer.
3. Create `mods/Directory.Build.props` with the path to the game's `Managed` folder:

   ```xml
   <Project>
     <PropertyGroup>
       <HollowKnightManagedPath>/home/you/.local/share/Steam/steamapps/common/Hollow Knight/hollow_knight_Data/Managed</HollowKnightManagedPath>
     </PropertyGroup>
   </Project>
   ```

   On Windows the folder is usually `C:\Program Files (x86)\Steam\steamapps\common\Hollow Knight\hollow_knight_Data\Managed`.

## Build and install

Close the game, then run from `mods/`:

```bash
dotnet build Mods.slnx
```

This builds all three mods and installs them into `<Managed>/Mods/`, replacing the installed versions. Start the game: the main menu lists the loaded mods in its top-left corner.

To get zip files without installing anything:

```bash
dotnet build Mods.slnx -c Release
```

The zips are in `<ModName>/Output/`. Unzip each into `<Managed>/Mods/<ModName>/`, and always install CoreMod with the others.

## Files

The game's save-data folder holds `ModLog.txt` (the mods' log), the mod settings and RecordMod's `Recordings/`:

- Linux: `~/.config/unity3d/Team Cherry/Hollow Knight`
- macOS: `~/Library/Application Support/unity.Team Cherry.Hollow Knight`
- Windows: `%USERPROFILE%\AppData\LocalLow\Team Cherry\Hollow Knight`
