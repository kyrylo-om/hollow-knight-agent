using System.Collections.Generic;
using System.Linq;

namespace CoreMod
{
    /// <summary>
    /// The PlayMaker FSM that drives a boss, with a stable numeric id per state.
    /// </summary>
    public class BossFsm
    {
        /// <summary>
        /// State id used when the active state is not in <see cref="States"/>.
        /// </summary>
        public const byte UnknownStateId = 0;

        public readonly string Name;                         // PlayMakerFSM.FsmName on the boss GameObject
        public readonly Dictionary<string, byte> States;     // State name -> id (1..255)
        private readonly Dictionary<byte, string> _names;    // id -> state name

        public BossFsm(string name, Dictionary<string, byte> states)
        {
            Name = name;
            States = states;
            _names = states.ToDictionary(s => s.Value, s => s.Key);
        }

        public byte StateId(string stateName) =>
            stateName != null && States.TryGetValue(stateName, out byte id) ? id : UnknownStateId;

        /// <summary>
        /// Returns the state name for an id, or null for <see cref="UnknownStateId"/> and unlisted ids.
        /// </summary>
        public string StateName(byte stateId) =>
            _names.TryGetValue(stateId, out string name) ? name : null;

        /// <summary>
        /// Packs a boss id (high byte) and state id (low byte) into <see cref="FrameDataHeader.BossFsmState"/>.
        /// </summary>
        public static ushort Pack(byte bossId, byte stateId) => (ushort)((bossId << 8) | stateId);
    }

    /// <summary>
    /// A Hall of Gods boss: stable numeric id, its main FSM, and its scene(s).
    /// </summary>
    public class BossInfo
    {
        public readonly byte Id;
        public readonly string Name;
        public readonly BossFsm Fsm;
        public readonly string SceneName;        // Hall of Gods scene
        public readonly string VariantSceneName; // Pantheon variant scene, or null if the pantheon reuses SceneName

        public BossInfo(byte id, string name, BossFsm fsm, string sceneName, string variantSceneName = null)
        {
            Id = id;
            Name = name;
            Fsm = fsm;
            SceneName = sceneName;
            VariantSceneName = variantSceneName;
        }
    }

    public static class BossRegistry
    {
        /// <summary>
        /// Id written to <see cref="EpisodeFileHeader.BossId"/> when the scene is not a known boss.
        /// </summary>
        public const byte UnknownBossId = 0;
        public const byte GruzMother = 1;
        public const byte VengeflyKing = 2;
        public const byte BroodingMawlek = 3;
        public const byte FalseKnight = 4;
        public const byte FailedChampion = 5;
        public const byte HornetProtector = 6;
        public const byte HornetSentinel = 7;
        public const byte MassiveMossCharger = 8;
        public const byte Flukemarm = 9;
        public const byte MantisLords = 10;
        public const byte SistersOfBattle = 11;
        public const byte Oblobbles = 12;
        public const byte HiveKnight = 13;
        public const byte BrokenVessel = 14;
        public const byte LostKin = 15;
        public const byte Nosk = 16;
        public const byte WingedNosk = 17;
        public const byte TheCollector = 18;
        public const byte GodTamer = 19;
        public const byte CrystalGuardian = 20;
        public const byte EnragedGuardian = 21;
        public const byte Uumuu = 22;
        public const byte TraitorLord = 23;
        public const byte GreyPrinceZote = 24;
        public const byte SoulWarrior = 25;
        public const byte SoulMaster = 26;
        public const byte SoulTyrant = 27;
        public const byte DungDefender = 28;
        public const byte WhiteDefender = 29;
        public const byte WatcherKnights = 30;
        public const byte NoEyes = 31;
        public const byte Marmu = 32;
        public const byte Galien = 33;
        public const byte Markoth = 34;
        public const byte Xero = 35;
        public const byte Gorb = 36;
        public const byte ElderHu = 37;
        public const byte OroAndMato = 38;
        public const byte PaintmasterSheo = 39;
        public const byte GreatNailsageSly = 40;
        public const byte PureVessel = 41;
        public const byte Grimm = 42;
        public const byte NightmareKingGrimm = 43;
        public const byte AbsoluteRadiance = 44;

        // Ids are persisted in episode files: append new entries, never renumber.
        public static readonly List<BossInfo> Bosses = new List<BossInfo>
        {
            new BossInfo(GruzMother,          "Gruz Mother",          BossFsms.GruzMother,         "GG_Gruz_Mother",       "GG_Gruz_Mother_V"),
            new BossInfo(VengeflyKing,        "Vengefly King",        BossFsms.VengeflyKing,       "GG_Vengefly",          "GG_Vengefly_V"),
            new BossInfo(BroodingMawlek,      "Brooding Mawlek",      BossFsms.BroodingMawlek,     "GG_Brooding_Mawlek",   "GG_Brooding_Mawlek_V"),
            new BossInfo(FalseKnight,         "False Knight",         BossFsms.FalseKnight,        "GG_False_Knight"),
            new BossInfo(FailedChampion,      "Failed Champion",      BossFsms.FailedChampion,     "GG_Failed_Champion"),
            new BossInfo(HornetProtector,     "Hornet Protector",     BossFsms.HornetProtector,    "GG_Hornet_1"),
            new BossInfo(HornetSentinel,      "Hornet Sentinel",      BossFsms.HornetSentinel,     "GG_Hornet_2"),
            new BossInfo(MassiveMossCharger, "Massive Moss Charger", BossFsms.MassiveMossCharger, "GG_Mega_Moss_Charger"),
            new BossInfo(Flukemarm,            "Flukemarm",            BossFsms.Flukemarm,          "GG_Flukemarm"),
            new BossInfo(MantisLords,         "Mantis Lords",         BossFsms.MantisLords,        "GG_Mantis_Lords"),
            new BossInfo(SistersOfBattle,    "Sisters of Battle",    BossFsms.SistersOfBattle,    "GG_Mantis_Lords_V"),
            new BossInfo(Oblobbles,            "Oblobbles",            BossFsms.Oblobbles,          "GG_Oblobbles"),
            new BossInfo(HiveKnight,          "Hive Knight",          BossFsms.HiveKnight,         "GG_Hive_Knight"),
            new BossInfo(BrokenVessel,        "Broken Vessel",        BossFsms.BrokenVessel,       "GG_Broken_Vessel"),
            new BossInfo(LostKin,             "Lost Kin",             BossFsms.LostKin,            "GG_Lost_Kin"),
            new BossInfo(Nosk,                 "Nosk",                 BossFsms.Nosk,               "GG_Nosk",              "GG_Nosk_V"),
            new BossInfo(WingedNosk,          "Winged Nosk",          BossFsms.WingedNosk,         "GG_Nosk_Hornet"),
            new BossInfo(TheCollector,        "The Collector",        BossFsms.TheCollector,       "GG_Collector",         "GG_Collector_V"),
            new BossInfo(GodTamer,            "God Tamer",            BossFsms.GodTamer,           "GG_God_Tamer"),
            new BossInfo(CrystalGuardian,     "Crystal Guardian",     BossFsms.CrystalGuardian,    "GG_Crystal_Guardian"),
            new BossInfo(EnragedGuardian,     "Enraged Guardian",     BossFsms.EnragedGuardian,    "GG_Crystal_Guardian_2"),
            new BossInfo(Uumuu,                "Uumuu",                BossFsms.Uumuu,              "GG_Uumuu",             "GG_Uumuu_V"),
            new BossInfo(TraitorLord,         "Traitor Lord",         BossFsms.TraitorLord,        "GG_Traitor_Lord"),
            new BossInfo(GreyPrinceZote,     "Grey Prince Zote",     BossFsms.GreyPrinceZote,     "GG_Grey_Prince_Zote"),
            new BossInfo(SoulWarrior,         "Soul Warrior",         BossFsms.SoulWarrior,        "GG_Mage_Knight",       "GG_Mage_Knight_V"),
            new BossInfo(SoulMaster,          "Soul Master",          BossFsms.SoulMaster,         "GG_Soul_Master"),
            new BossInfo(SoulTyrant,          "Soul Tyrant",          BossFsms.SoulTyrant,         "GG_Soul_Tyrant"),
            new BossInfo(DungDefender,        "Dung Defender",        BossFsms.DungDefender,       "GG_Dung_Defender"),
            new BossInfo(WhiteDefender,       "White Defender",       BossFsms.WhiteDefender,      "GG_White_Defender"),
            new BossInfo(WatcherKnights,      "Watcher Knights",      BossFsms.WatcherKnights,     "GG_Watcher_Knights"),
            new BossInfo(NoEyes,              "No Eyes",              BossFsms.NoEyes,             "GG_Ghost_No_Eyes",     "GG_Ghost_No_Eyes_V"),
            new BossInfo(Marmu,                "Marmu",                BossFsms.Marmu,              "GG_Ghost_Marmu",       "GG_Ghost_Marmu_V"),
            new BossInfo(Galien,               "Galien",               BossFsms.Galien,             "GG_Ghost_Galien"),
            new BossInfo(Markoth,              "Markoth",              BossFsms.Markoth,            "GG_Ghost_Markoth",     "GG_Ghost_Markoth_V"),
            new BossInfo(Xero,                 "Xero",                 BossFsms.Xero,               "GG_Ghost_Xero",        "GG_Ghost_Xero_V"),
            new BossInfo(Gorb,                 "Gorb",                 BossFsms.Gorb,               "GG_Ghost_Gorb",        "GG_Ghost_Gorb_V"),
            new BossInfo(ElderHu,              "Elder Hu",             BossFsms.ElderHu,            "GG_Ghost_Hu"),
            new BossInfo(OroAndMato,           "Oro & Mato",           BossFsms.OroAndMato,         "GG_Nailmasters"),
            new BossInfo(PaintmasterSheo,     "Paintmaster Sheo",     BossFsms.PaintmasterSheo,    "GG_Painter"),
            new BossInfo(GreatNailsageSly,   "Great Nailsage Sly",   BossFsms.GreatNailsageSly,   "GG_Sly"),
            new BossInfo(PureVessel,          "Pure Vessel",          BossFsms.PureVessel,         "GG_Hollow_Knight"),
            new BossInfo(Grimm,                "Grimm",                BossFsms.Grimm,              "GG_Grimm"),
            new BossInfo(NightmareKingGrimm, "Nightmare King Grimm", BossFsms.NightmareKingGrimm, "GG_Grimm_Nightmare"),
            new BossInfo(AbsoluteRadiance,    "Absolute Radiance",    BossFsms.AbsoluteRadiance,   "GG_Radiance")
        };

        /// <summary>
        /// Returns the boss fought in the given scene (Hall of Gods or pantheon variant), or null.
        /// </summary>
        public static BossInfo FindBossByScene(string sceneName) =>
            Bosses.FirstOrDefault(b => b.SceneName == sceneName || b.VariantSceneName == sceneName);
    }
}
