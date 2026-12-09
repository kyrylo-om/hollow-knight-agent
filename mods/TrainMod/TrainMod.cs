using CoreMod;
using Modding;
using UnityEngine;

namespace TrainMod
{
    public class TrainMod : Mod, ITogglableMod
    {
        public static TrainMod Instance { get; private set; }

        private TcpServer _tcpServer;
        private AgentSession _session;

        public TrainMod() : base("TrainMod") { }

        public override string GetVersion() => GetType().Assembly.GetName().Version.ToString();

        public override void Initialize()
        {
            Instance = this;

            Log("Initializing TrainMod...");
            LogStructSizes();
            RenderingManager.Hook();
            InputInjector.Hook();

            _tcpServer = new TcpServer(TcpServer.ResolvePort());
            _tcpServer.Start();
            _session = new AgentSession(_tcpServer);

            TelemetryProvider.RegisterConsumer(_session);
            ModHooks.HeroUpdateHook += OnHeroUpdate;

            Log($"TrainMod initialized. Agent protocol {Protocol.Version} on 127.0.0.1:{_tcpServer.Port} " +
                $"(set with {TcpServer.PortArgument} or {TcpServer.PortEnvironmentVariable}).");
            Log("  [0]: Toggle Rendering (headless/ML speedup)");
            Log("  [9]: Toggle frame cap (fast-forward with rendering on)");
            Log("  [5]: Restart current boss encounter");
            Log("  [6]: Log TCP connection status");
        }

        public void Unload()
        {
            ModHooks.HeroUpdateHook -= OnHeroUpdate;
            TelemetryProvider.UnregisterConsumer(_session);

            InputInjector.Unhook();
            RenderingManager.Unhook();

            if (_tcpServer != null)
            {
                _tcpServer.Dispose();
                _tcpServer = null;
            }
            _session = null;

            Instance = null;
            Log("Unloaded TrainMod.");
        }

        private void OnHeroUpdate()
        {
            _session?.Update();

            // Hotkey 0: Toggle rendering (headless / fast ML training)
            if (Input.GetKeyDown(KeyCode.Alpha0) || Input.GetKeyDown(KeyCode.Keypad0))
            {
                bool isRendering = RenderingManager.ToggleRendering();
                Log($"Toggled rendering: {(isRendering ? "ON" : "OFF (Headless / ML Speedup)")}");
            }

            // Hotkey 9: Toggle the frame cap without touching rendering
            if (Input.GetKeyDown(KeyCode.Alpha9) || Input.GetKeyDown(KeyCode.Keypad9))
            {
                if (!GameClock.IsEnabled)
                {
                    Log("[Hotkey 9] Fixed clock is off (CoreMod menu): without it the frame cap doesn't change the game's speed.");
                }
                else
                {
                    GameClock.FrameCapped = !GameClock.FrameCapped;
                    Log($"[Hotkey 9] Frame cap {(GameClock.FrameCapped ? $"ON: {GameClock.RealTimeFrameRate} fps (real time)" : "OFF: as fast as the game can render")}");
                }
            }

            // Hotkey 5: Restart boss encounter
            if (Input.GetKeyDown(KeyCode.Alpha5) || Input.GetKeyDown(KeyCode.Keypad5))
            {
                Log("[Hotkey 5] Restarting boss encounter...");
                BossSceneHelper.ReloadBoss();
            }

            // Hotkey 6: Status check
            if (Input.GetKeyDown(KeyCode.Alpha6) || Input.GetKeyDown(KeyCode.Keypad6))
            {
                Log($"[TrainMod Status] Port {_tcpServer?.Port}, listening: {_tcpServer?.IsRunning}, " +
                    $"agent connected: {_session?.IsConnected}, agent owns the fight: {_session?.OwnsEpisode}, " +
                    $"input injecting: {InputInjector.IsInjecting}, fixed clock: {GameClock.IsEnabled}");
            }
        }

        /// <summary>The Python side asserts the same sizes (agent/game/protocol.py).</summary>
        private unsafe void LogStructSizes()
        {
            Log($"Struct sizes: EpisodeFileHeader {sizeof(EpisodeFileHeader)}, FrameDataHeader {sizeof(FrameDataHeader)}, " +
                $"EntityData {sizeof(EntityData)} (expected 40, 88, 40).");
        }
    }
}
