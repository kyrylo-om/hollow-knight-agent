using System;
using System.Linq;
using CoreMod;
using UnityEngine;

namespace TrainMod
{
    /// <summary>
    /// One agent connection: handshake, fights, steps and resets (protocol: agent/README.md).
    ///
    /// Outside a fight the game runs normally and <see cref="Update"/> polls the socket every frame without blocking.
    /// A fight that starts while an agent is connected belongs to the agent: the game sends EpisodeStart and the
    /// fight's first frame, then blocks on the main thread for the next message. A Step of n ticks runs without
    /// blocking and is answered with its n frames; the game then blocks again. With CoreMod's fixed clock on,
    /// blocking costs no game time.
    /// </summary>
    public class AgentSession : ITelemetryConsumer
    {
        // A reset blocked this long by a state that also comes and goes in normal play (a scene loading, the knight
        // getting up in the Hall of Gods) is reported to the agent
        private const int ReportBlockedAfterFrames = 150; // 3 s of game time

        private readonly TcpServer _server;
        private readonly PayloadBuilder _message = new PayloadBuilder();
        private readonly PayloadBuilder _frames = new PayloadBuilder();

        private bool _helloDone;

        // The fight the agent owns
        private bool _ownsEpisode;
        private uint _episode;
        private bool _awaitingFirstFrame;
        private EpisodeStatus _lastStatus;

        // The step being run: its masks, and the Frames reply being filled
        private readonly byte[] _stepMasks = new byte[byte.MaxValue];
        private int _stepLength;
        private bool _framesOpen;
        private int _framesCount;
        private uint _replySeq;

        // Reset: requested, then started once EnterBoss accepted it, cleared when its fight begins
        private bool _resetPending;
        private bool _resetStarted;
        private uint _resetSeq;
        private BossInfo _resetBoss;
        private BossDifficulty _resetDifficulty;
        private string _resetBlockedReason; // What keeps the reset from starting, counted and reported once
        private int _resetBlockedFrames;
        private bool _resetBlockedReported;

        // Any fight (owned or not) that ended with a death or a win, while its scene is still loaded
        private EpisodeStatus _lastSeenStatus;
        private bool _fightEndedInScene;

        public AgentSession(TcpServer server)
        {
            _server = server;
        }

        public bool IsConnected => _server.IsConnected;
        public bool OwnsEpisode => _ownsEpisode;

        // =====================================================================
        // Per frame (Update): accept, handshake, messages outside fights, resets
        // =====================================================================

        public void Update()
        {
            if (_server.TryAccept()) SendHello();

            if (BossSceneController.Instance == null) _fightEndedInScene = false;

            // While the agent owns a fight, its messages are read by the blocking wait in OnFrame instead.
            while (_server.IsConnected && !_ownsEpisode && _server.HasIncoming())
            {
                if (!_server.ReadMessage(out MessageType type, out byte[] payload, out int length))
                {
                    OnDisconnected();
                    return;
                }
                HandleIdleMessage(type, payload, length);
            }

            TryStartReset();
        }

        private void HandleIdleMessage(MessageType type, byte[] payload, int length)
        {
            if (!_helloDone)
            {
                if (type != MessageType.Hello)
                {
                    Fail(0, ErrorCode.BadMessage, $"expected Hello, got {type}");
                    return;
                }
                ReceiveHello(payload, length);
                return;
            }

            switch (type)
            {
                case MessageType.Reset:
                    ReceiveReset(payload, length);
                    break;
                case MessageType.Step when length >= Protocol.StepHeaderSize:
                    SendError(BitConverter.ToUInt32(payload, 0), ErrorCode.NoEpisode, "no fight is running; send Reset first");
                    break;
                default:
                    Fail(0, ErrorCode.BadMessage, $"unexpected {type} ({length} bytes) outside a fight");
                    break;
            }
        }

        // =====================================================================
        // Handshake
        // =====================================================================

        private void SendHello()
        {
            _helloDone = false;
            _message.Clear();
            _message.WriteUInt16(Protocol.Version);
            _message.WriteByte(GameClock.IsEnabled ? (byte)1 : (byte)0);
            _message.WriteByte(0);
            _message.WriteUInt64(EpisodeFileHeader.ExpectedMagic);
            _message.WriteFloat(Time.fixedDeltaTime);
            Send(MessageType.Hello);
        }

        private void ReceiveHello(byte[] payload, int length)
        {
            if (length != Protocol.HelloSize)
            {
                Fail(0, ErrorCode.BadMessage, $"Hello has {length} bytes, expected {Protocol.HelloSize}");
                return;
            }

            ushort version = BitConverter.ToUInt16(payload, 0);
            ulong magic = BitConverter.ToUInt64(payload, 4);
            if (version != Protocol.Version || magic != EpisodeFileHeader.ExpectedMagic)
            {
                Fail(0, ErrorCode.VersionMismatch,
                    $"agent speaks protocol {version} / data 0x{magic:X}, game speaks {Protocol.Version} / 0x{EpisodeFileHeader.ExpectedMagic:X}");
                return;
            }

            _helloDone = true;
            Modding.Logger.Log("[TrainMod] Agent handshake done.");
            if (!GameClock.IsEnabled)
            {
                Modding.Logger.LogError(
                    "[TrainMod] Fixed clock is OFF (CoreMod menu): game time follows the wall clock, " +
                    "so lockstep with the agent is not exact. Turn it on before training.");
            }
        }

        // =====================================================================
        // Reset
        // =====================================================================

        private void ReceiveReset(byte[] payload, int length)
        {
            if (length != Protocol.ResetSize)
            {
                Fail(0, ErrorCode.BadMessage, $"Reset has {length} bytes, expected {Protocol.ResetSize}");
                return;
            }

            uint seq = BitConverter.ToUInt32(payload, 0);
            byte bossId = payload[4];
            byte difficulty = payload[5];

            BossInfo boss = BossRegistry.Bosses.FirstOrDefault(b => b.Id == bossId);
            if (boss == null)
            {
                SendError(seq, ErrorCode.UnknownBoss, $"no boss with id {bossId}");
                return;
            }
            if (difficulty > (byte)BossDifficulty.Radiant)
            {
                Fail(seq, ErrorCode.BadMessage, $"difficulty {difficulty} is not 0..2");
                return;
            }

            if (_ownsEpisode)
            {
                // Abandon the running fight; its remaining frames are ignored until the scene reloads
                SendEpisodeEnd(EpisodeStatus.Aborted);
                _ownsEpisode = false;
                InputInjector.Reset();
            }

            _resetPending = true;
            _resetStarted = false;
            _resetSeq = seq;
            _resetBoss = boss;
            _resetDifficulty = (BossDifficulty)difficulty;
            _resetBlockedReason = null;
            Modding.Logger.Log($"[TrainMod] Reset requested: {boss.Name} ({_resetDifficulty}).");
        }

        /// <summary>
        /// Enters the requested boss once the game can take a scene transition. After a death or a win the game
        /// returns to the Hall of Gods by itself, so wait for that instead of racing it: a boss entered from the old
        /// scene is followed by that scene's own return (seconds after a win), and the agent's fight never starts.
        /// Then wait for the knight to finish entering the hall.
        /// </summary>
        private void TryStartReset()
        {
            if (!_resetPending || _resetStarted || !_server.IsConnected) return;

            var gm = GameManager.instance;
            var hc = HeroController.instance;
            if (gm == null || hc == null || gm.IsInSceneTransition || _fightEndedInScene) return;

            string blocked = ResetBlockedBy(gm, hc, out bool lasting);
            if (blocked != null)
            {
                ReportResetBlocked(blocked, lasting);
                return;
            }

            if (BossSceneHelper.EnterBoss(_resetBoss.SceneName, _resetDifficulty))
            {
                _resetStarted = true;
            }
        }

        /// <summary>
        /// Why the knight can't be sent into a fight now, or null. A knight taken from a bench has no gravity in the
        /// fight: the bench turns it off and turns it back on only when the knight gets up.
        /// <paramref name="lasting"/>: the state stays until the player acts, so it is reported at once.
        /// After a death or a win in the Hall of Gods the knight lies before the statue: this gets it up.
        /// </summary>
        private static string ResetBlockedBy(GameManager gm, HeroController hc, out bool lasting)
        {
            lasting = true;
            if (gm.gameState == GlobalEnums.GameState.PAUSED) return "the game is paused";
            if (PlayerData.instance.atBench) return "the knight is sitting on a bench; get up to start the fight";

            lasting = false;
            if (gm.gameState != GlobalEnums.GameState.PLAYING) return $"the game is not in play ({gm.gameState})";
            string wake = BossSceneHelper.GetKnightUp(hc);
            if (wake != null) return $"the knight is getting up in front of the statue (Dream Return FSM in '{wake}')";
            return null;
        }

        private void ReportResetBlocked(string reason, bool lasting)
        {
            if (reason != _resetBlockedReason)
            {
                _resetBlockedReason = reason;
                _resetBlockedFrames = 0;
                _resetBlockedReported = false;
            }
            if (_resetBlockedReported || !lasting && ++_resetBlockedFrames < ReportBlockedAfterFrames) return;

            _resetBlockedReported = true;
            Modding.Logger.Log($"[TrainMod] Reset waits: {reason}.");
            _message.Clear();
            _message.WriteUInt32(_resetSeq);
            _message.WriteText(reason);
            Send(MessageType.ResetBlocked);
        }

        // =====================================================================
        // Fights (ITelemetryConsumer, called from the physics tick)
        // =====================================================================

        public void OnEpisodeStart(EpisodeFileHeader header)
        {
            _lastSeenStatus = EpisodeStatus.InProgress;
            _fightEndedInScene = false; // Fights start in a new scene: the old one is gone
            if (!_server.IsConnected || !_helloDone) return;
            if (_resetPending && !_resetStarted) return; // The pending reset replaces this fight

            _replySeq = _resetPending ? _resetSeq : 0; // 0: a fight the agent didn't ask for (entered by hand)
            _resetPending = false;
            _resetStarted = false;

            _episode++;
            _ownsEpisode = true;
            _awaitingFirstFrame = true;
            _stepLength = 0; // The first frame is sent alone
            _lastStatus = EpisodeStatus.InProgress;

            _message.Clear();
            _message.WriteUInt32(_episode);
            _message.WriteStruct(in header);
            Send(MessageType.EpisodeStart);
        }

        public void OnFrame(in FrameDataHeader frame, EntityData[] entities, int entityCount)
        {
            _lastSeenStatus = frame.IsDone;
            if (!_ownsEpisode) return;

            if (_awaitingFirstFrame)
            {
                _awaitingFirstFrame = false;
                OpenFrames(_replySeq);
            }
            else if (!_framesOpen)
            {
                return;
            }

            _frames.WriteStruct(in frame);
            _frames.WriteEntities(entities, entityCount);
            _framesCount++;
            _lastStatus = frame.IsDone;

            if (frame.IsDone != EpisodeStatus.InProgress)
            {
                CloseFrames(); // OnEpisodeEnd follows in the same tick
                return;
            }

            if (_framesCount < _stepLength)
            {
                InputInjector.ApplyAction((ActionButtons)_stepMasks[_framesCount]);
                return;
            }

            CloseFrames();
            WaitForAgent();
        }

        public void OnEpisodeEnd()
        {
            if (_lastSeenStatus == EpisodeStatus.KnightDied || _lastSeenStatus == EpisodeStatus.BossDefeated)
            {
                _fightEndedInScene = true;
            }

            if (!_ownsEpisode) return;

            if (_framesOpen) CloseFrames(); // A step cut short without a terminal frame (the scene was left)
            SendEpisodeEnd(_lastStatus != EpisodeStatus.InProgress ? _lastStatus : EpisodeStatus.Aborted);
            _ownsEpisode = false;
            InputInjector.Reset();
        }

        /// <summary>
        /// Blocks the main thread (and with it the game) until the agent sends its next Step or Reset. A Reset
        /// answered with an Error (an unknown boss) keeps the fight, so the wait goes on.
        /// </summary>
        private void WaitForAgent()
        {
            _stepLength = 0;
            while (_ownsEpisode && !_framesOpen)
            {
                if (!_server.ReadMessage(out MessageType type, out byte[] payload, out int length))
                {
                    OnDisconnected();
                    return;
                }

                switch (type)
                {
                    case MessageType.Step:
                        ReceiveStep(payload, length);
                        break;
                    case MessageType.Reset:
                        ReceiveReset(payload, length);
                        break;
                    default:
                        Fail(0, ErrorCode.BadMessage, $"unexpected {type} ({length} bytes) during a fight");
                        break;
                }
            }
        }

        private void ReceiveStep(byte[] payload, int length)
        {
            if (length < Protocol.StepHeaderSize)
            {
                Fail(0, ErrorCode.BadMessage, $"Step has {length} bytes");
                return;
            }

            uint seq = BitConverter.ToUInt32(payload, 0);
            int n = payload[4];
            if (n == 0 || length != Protocol.StepHeaderSize + n)
            {
                Fail(seq, ErrorCode.BadMessage, $"Step with n={n} has {length} bytes, expected {Protocol.StepHeaderSize + n} and n >= 1");
                return;
            }

            Array.Copy(payload, Protocol.StepHeaderSize, _stepMasks, 0, n);
            _stepLength = n;
            OpenFrames(seq);
            InputInjector.ApplyAction((ActionButtons)_stepMasks[0]); // Drives the next tick
        }

        // =====================================================================
        // Messages
        // =====================================================================

        private void OpenFrames(uint seq)
        {
            _frames.Clear();
            _frames.WriteUInt32(seq);
            _frames.WriteUInt32(_episode);
            _frames.WriteByte(0); // Frame count, set in CloseFrames
            _framesCount = 0;
            _framesOpen = true;
        }

        private void CloseFrames()
        {
            _framesOpen = false;
            _frames.SetByte(8, (byte)_framesCount);
            if (!_server.Send(MessageType.Frames, _frames)) OnDisconnected();
        }

        private void SendEpisodeEnd(EpisodeStatus status)
        {
            _message.Clear();
            _message.WriteUInt32(_episode);
            _message.WriteByte((byte)status);
            Send(MessageType.EpisodeEnd);
            Modding.Logger.Log($"[TrainMod] Agent fight {_episode} ended: {status}.");
        }

        private void SendError(uint seq, ErrorCode code, string text)
        {
            Modding.Logger.LogWarn($"[TrainMod] Agent error {code}: {text}");
            _message.Clear();
            _message.WriteUInt32(seq);
            _message.WriteByte((byte)code);
            _message.WriteText(text);
            Send(MessageType.Error);
        }

        /// <summary>Reports a protocol violation and closes the connection: the stream can't be trusted anymore.</summary>
        private void Fail(uint seq, ErrorCode code, string text)
        {
            SendError(seq, code, text);
            _server.Disconnect();
            OnDisconnected();
        }

        private void Send(MessageType type)
        {
            if (!_server.Send(type, _message)) OnDisconnected();
        }

        private void OnDisconnected()
        {
            _helloDone = false;
            _ownsEpisode = false;
            _awaitingFirstFrame = false;
            _framesOpen = false;
            _stepLength = 0;
            _resetPending = false;
            _resetStarted = false;
            InputInjector.Reset();
        }
    }
}
