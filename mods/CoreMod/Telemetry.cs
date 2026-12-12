using System;
using System.Runtime.InteropServices;

namespace CoreMod
{
    /// <summary>
    /// Physical controller buttons (1 byte).
    /// </summary>
    [Flags]
    public enum ActionButtons : byte
    {
        None      = 0,
        Jump      = 1 << 0,
        Attack    = 1 << 1,
        Dash      = 1 << 2,
        QuickCast = 1 << 3, // Quick cast button (with Up/Down for other spells); never focuses
        Left      = 1 << 4,
        Right     = 1 << 5,
        Up        = 1 << 6,
        Down      = 1 << 7
    }

    /// <summary>
    /// Knight combat, movement, and recovery flags (2 bytes).
    /// </summary>
    [Flags]
    public enum KnightFlags : ushort
    {
        None            = 0,
        OnGround        = 1 << 0,
        TouchingWall    = 1 << 1,
        WallSliding     = 1 << 2,
        IsDashing       = 1 << 3,
        IsInvulnerable  = 1 << 4,
        CanDoubleJump   = 1 << 5,
        CanDash         = 1 << 6,
        CanAttack       = 1 << 7,  // True if nail cooldown == 0 (can swing)
        IsFocusing      = 1 << 8,  // True if channeling heal (immobilized)
        IsRecoiling     = 1 << 9,  // True if in hitstun / pogo bounce
        IsAttacking     = 1 << 10, // True during active nail swing frames
        IsCasting       = 1 << 11, // True while the game has taken control from the knight (spell casts)
        IsShadowDashing = 1 << 12,
        CanCast         = 1 << 13  // True if a spell can be cast now and there is soul for it
    }

    /// <summary>
    /// 1-bit flags packed into a single byte.
    /// Combines directional facings, invulnerability, and per-tick hit signals.
    /// </summary>
    [Flags]
    public enum FrameFlags : byte
    {
        None              = 0,
        BossFacingRight   = 1 << 0,
        KnightFacingRight = 1 << 1,
        BossInvulnerable  = 1 << 2,
        BossHit           = 1 << 3, // True if boss took damage this tick
        KnightHit         = 1 << 4, // True if knight took damage this tick
        // Bits 5..7 reserved for future flags
    }

    public enum EntityType : byte
    {
        Unknown       = 0,
        Projectile    = 1, // Moved by a dynamic physics body: needles, fireballs, barrels
        Hazard        = 2, // Anything else: floor spikes, beams, shockwaves
        Minion        = 3, // Has health: summoned adds, destructible barbs
        Shockwave     = 4, // HKDATA04 only (named by the old rules); now Hazard
    }

    public enum EpisodeStatus : byte
    {
        InProgress   = 0,
        KnightDied   = 1,
        BossDefeated = 2,
        Aborted      = 3
    }

    public static class FrameFlagsPacking
    {
        public static FrameFlags Pack(
            bool bossFacingRight,
            bool knightFacingRight,
            bool bossInvulnerable,
            bool bossHit,
            bool knightHit)
        {
            FrameFlags flags = FrameFlags.None;
            if (bossFacingRight)   flags |= FrameFlags.BossFacingRight;
            if (knightFacingRight) flags |= FrameFlags.KnightFacingRight;
            if (bossInvulnerable)  flags |= FrameFlags.BossInvulnerable;
            if (bossHit)           flags |= FrameFlags.BossHit;
            if (knightHit)         flags |= FrameFlags.KnightHit;
            return flags;
        }
    }

    // =========================================================================
    // 1. Episode File Header (Written ONCE at file start: 40 bytes)
    // =========================================================================
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct EpisodeFileHeader
    {
        // 8-byte field (Offset 0..7)
        public ulong Magic;               // 0x3530415441444B48 ("HKDATA05" ASCII little-endian) (8 bytes)

        // 4-byte fields (Offsets 8..31)
        public float ArenaMinX;           // Arena left wall (4 bytes)
        public float ArenaMaxX;           // Arena right wall (4 bytes)
        public float ArenaMinY;           // Arena floor (4 bytes)
        public float ArenaMaxY;           // Arena ceiling (4 bytes)
        public float KnightBoundWidth;    // Knight collider half-width (4 bytes)
        public float KnightBoundHeight;   // Knight collider half-height (4 bytes)

        // 1-byte fields (Offsets 32..35)
        public byte BossId;               // BossInfo.Id from BossRegistry.Bosses, 0 = unknown (1 byte)
        public byte BossDifficulty;       // 0 = Attuned, 1 = Ascended, 2 = Radiant (1 byte)
        public byte NailDamage;           // 5 (Old), 9 (Sharpened), 13 (Channeled), 17 (Coiled), 21 (Pure) (1 byte)
        public byte MaxHealth;            // Max masks (5..9) (1 byte)

        // Trailing padding field (Offsets 36..39) -> aligns struct to 40 bytes (multiple of 8)
        public int Reserved;              // Alignment padding to 40 bytes (4 bytes)

        // HKDATA05: entities follow EntityCollector (warnings, kinds from components, transform velocities)
        public static readonly ulong ExpectedMagic = 0x3530415441444B48; // "HKDATA05"
    }

    // =========================================================================
    // 2. Dynamic Entity Record (40 bytes)
    // =========================================================================
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct EntityData
    {
        // 4-byte fields (32 bytes: Offsets 0..31)
        public float X;                   // Arena coordinate X (4 bytes)
        public float Y;                   // Arena coordinate Y (4 bytes)
        public float Vx;                  // Velocity X (4 bytes)
        public float Vy;                  // Velocity Y (4 bytes)
        public float BoundWidth;          // Half-width (4 bytes)
        public float BoundHeight;         // Half-height (4 bytes)
        public float Rotation;            // Z-rotation angle in degrees (0..360) (4 bytes)
        public float Progress;            // Seconds since the warning began (0 while damaging) (4 bytes)

        // 2-byte fields (4 bytes: Offsets 32..35)
        public short EntityId;            // Unique instance ID (2 bytes)
        public short Hp;                  // Current HP for secondary boss / breakable entity (2 bytes)

        // 1-byte fields (2 bytes: Offsets 36..37)
        public EntityType Kind;           // EntityType enum (1 byte)
        public byte Flags;                // Bit 0: facing_right, Bit 1: invulnerable, Bit 2: damages_knight (1 byte)

        // Trailing alignment (2 bytes: Offsets 38..39) -> rounds struct up to 40 bytes
        public ushort Reserved;           // Trailing alignment to 40 bytes (2 bytes)
    }

    // =========================================================================
    // 3. Fixed Frame Header (88 bytes)
    // =========================================================================
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct FrameDataHeader
    {
        // --- 4-byte fields (72 bytes: Offsets 0..71) ---
        public uint FrameId;              // timestamp = frame_id * 0.02s (4 bytes)
        public float KnightX;             // Absolute arena position X (4 bytes)
        public float KnightY;             // Absolute arena position Y (4 bytes)
        public float KnightVx;            // Velocity X (4 bytes)
        public float KnightVy;            // Velocity Y (4 bytes)
        public float NailCooldown;        // Seconds until next nail swing (4 bytes)
        public float DashCooldown;        // Seconds until next dash (4 bytes)
        public float ShadowDashCooldown;  // Seconds until the next dash is a shadow dash, 0 = available (4 bytes)
        public float InvulnRemaining;     // Seconds of invulnerability left, incl. an active shadow dash (4 bytes)
        public float FocusProgress;       // Heal channel progress 0..1 (4 bytes)

        // --- Boss Kinematics & Health (36 bytes) ---
        public float BossX;               // Collider center X, not transform origin (4 bytes)
        public float BossY;               // Collider center Y, not transform origin (4 bytes)
        public float BossVx;              // Velocity X (4 bytes)
        public float BossVy;              // Velocity Y (4 bytes)
        public int BossHp;                // Current Boss HP (4 bytes)
        public float FsmStateTime;        // Seconds spent in the active FSM state (4 bytes)
        public float BossBoundWidth;      // Collision half-width (4 bytes)
        public float BossBoundHeight;     // Collision half-height (4 bytes)

        // --- 2-byte fields (6 bytes: Offsets 72..77) ---
        public KnightFlags KnightFlags;   // Bitmask of knight movement/combat state (2 bytes)
        public ushort BossFsmState;       // Active boss FSM state: BossId << 8 | BossFsms state id (2 bytes)
        public ushort PrevFsmState;       // Previous boss FSM state, same encoding (2 bytes)

        // --- 1-byte fields (8 bytes: Offsets 78..85) ---
        public byte KnightHp;             // Current HP (0..9) (1 byte)
        public byte KnightMp;             // Current MP / Soul (0..99) (1 byte)
        public byte KnightMpReserve;      // Reserve soul vessels (0..3) (1 byte)
        public EpisodeStatus IsDone;      // Episode status enum (1 byte)
        public byte EntityCount;          // Number of EntityData structs following this header (1 byte)
        public FrameFlags Flags;          // BossHit, KnightHit, Facings, Invulnerability (1 byte)
        public ActionButtons ActionPressed;// Newly pressed buttons bitmask (1 byte)
        public ActionButtons ActionHeld;  // Held down buttons bitmask (1 byte)

        // --- Alignment Padding (2 bytes: Offsets 86..87) ---
        public ushort Reserved;           // Rounds struct to 88 bytes (divisible by 4) (2 bytes)
    }
}
