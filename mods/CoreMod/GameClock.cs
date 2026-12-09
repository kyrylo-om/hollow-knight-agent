using UnityEngine;

namespace CoreMod
{
    /// <summary>
    /// Ties game time to rendered frames instead of the wall clock: every frame advances game time by exactly
    /// one physics tick, so each FixedUpdate is followed by one Update. Without it, a slow agent makes Unity run
    /// several ticks between two Updates (input read only once, boss FSMs jumping ahead), and frame-rate
    /// dependent mechanics such as jump height change with rendering on or off.
    ///
    /// Frames are capped at the physics rate (50 per second = real time). Lifting the cap (TrainMod's rendering
    /// toggle) runs the game faster than real time, and a main thread blocked on the agent costs no game time.
    /// </summary>
    public static class GameClock
    {
        private const int ReportFrames = 1000;

        private static bool _enabled;
        private static float _savedCaptureDeltaTime;
        private static int _savedVSync;
        private static int _savedTargetFrameRate;
        private static bool _frameCapped = true;

        private static int _ticksSinceUpdate;
        private static readonly int[] _framesByTicks = new int[3]; // Frames with 0, 1 and 2+ physics ticks
        private static int _framesCounted;

        public static bool IsEnabled => _enabled;

        /// <summary>Frames per second that make the fixed clock run in real time (the physics rate).</summary>
        public static int RealTimeFrameRate => Mathf.RoundToInt(1f / Time.fixedDeltaTime);

        /// <summary>
        /// Frames capped at <see cref="RealTimeFrameRate"/> (real time), or uncapped (as fast as the game can render).
        /// Kept while the clock is on, even when the game changes the frame rate.
        /// </summary>
        public static bool FrameCapped
        {
            get => _frameCapped;
            set
            {
                _frameCapped = value;
                if (_enabled) Application.targetFrameRate = TargetFrameRate;
            }
        }

        private static int TargetFrameRate => _frameCapped ? RealTimeFrameRate : -1;

        public static void Enable()
        {
            if (_enabled) return;
            _enabled = true;

            _savedCaptureDeltaTime = Time.captureDeltaTime;
            _savedVSync = QualitySettings.vSyncCount;
            _savedTargetFrameRate = Application.targetFrameRate;

            Time.captureDeltaTime = Time.fixedDeltaTime;
            QualitySettings.vSyncCount = 0; // VSync overrides targetFrameRate and would run the game at the monitor's rate
            Application.targetFrameRate = TargetFrameRate;

            Modding.Logger.Log(
                $"[GameClock] Fixed clock ON: fixedDeltaTime={Time.fixedDeltaTime}, maximumDeltaTime={Time.maximumDeltaTime}, " +
                $"frame cap {Application.targetFrameRate} (was vSync={_savedVSync}, targetFrameRate={_savedTargetFrameRate})");
        }

        public static void Disable()
        {
            if (!_enabled) return;
            _enabled = false;

            Time.captureDeltaTime = _savedCaptureDeltaTime;
            QualitySettings.vSyncCount = _savedVSync;
            Application.targetFrameRate = _savedTargetFrameRate;

            Modding.Logger.Log("[GameClock] Fixed clock OFF: game time follows the wall clock again.");
        }

        /// <summary>Call once per FixedUpdate.</summary>
        public static void OnFixedUpdate()
        {
            _ticksSinceUpdate++;
        }

        /// <summary>
        /// Call once per Update. Re-applies the clock if the game changed it, and logs how many physics ticks ran
        /// per frame every <see cref="ReportFrames"/> frames (all frames should have exactly 1 while the clock is on).
        /// </summary>
        public static void OnUpdate()
        {
            if (_enabled && (Time.captureDeltaTime != Time.fixedDeltaTime || QualitySettings.vSyncCount != 0 ||
                             Application.targetFrameRate != TargetFrameRate))
            {
                Modding.Logger.LogWarn(
                    $"[GameClock] Clock changed by the game (captureDeltaTime={Time.captureDeltaTime}, " +
                    $"vSync={QualitySettings.vSyncCount}, targetFrameRate={Application.targetFrameRate}); applying it again.");
                Time.captureDeltaTime = Time.fixedDeltaTime;
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = TargetFrameRate;
            }

            _framesByTicks[Mathf.Min(_ticksSinceUpdate, 2)]++;
            _ticksSinceUpdate = 0;
            if (++_framesCounted < ReportFrames) return;

            _framesByTicks[0] = _framesByTicks[1] = _framesByTicks[2] = 0;
            _framesCounted = 0;
        }
    }
}
