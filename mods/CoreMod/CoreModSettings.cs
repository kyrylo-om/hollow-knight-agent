namespace CoreMod
{
    public class CoreModSettings
    {
        /// <summary>Log episode headers and every telemetry frame at debug level.</summary>
        public bool Logging = true;

        /// <summary>Tie game time to frames (see GameClock). Recordings and training should use the same value.</summary>
        public bool FixedClock = true;
    }
}
