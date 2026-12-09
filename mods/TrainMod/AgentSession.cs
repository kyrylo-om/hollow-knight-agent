using System;
using System.Linq;
using CoreMod;
using UnityEngine;

namespace TrainMod
{
    /// <summary>
    /// One agent connection: handshake, fights, steps and resets (protocol: server/README.md).
    ///
    /// Outside a fight the game runs normally and <see cref="Update"/> polls the socket every frame without blocking.
    /// A fight that starts while an agent is connected belongs to the agent: the game sends EpisodeStart and the
    /// fight's first frame, then blocks on the main thread for the next message. A Step of n ticks runs without
    /// blocking and is answered with its n frames; the game then blocks again. With CoreMod's fixed clock on,
    /// blocking costs no game time.
    /// </summary>
    public class AgentSession : ITelemetryConsumer
    {
        private const int MaxSceneExitWaitFrames = 500; // 10 s of game time; then a reset enters the boss anyway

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
        private int _resetWaitFrames;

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
            _resetWaitFrames = 0;
            Modding.Logger.Log($"[TrainMod] Reset requested: {boss.Name} ({_resetDifficulty}).");
        }

        /// <summary>
        /// Enters the requested boss once the game can take a scene transition. After a death or a win the game
        /// returns to the Hall of Gods by itself, so wait for that instead of racing it.
        /// </summary>
        private void TryStartReset()
        {
            if (!_resetPending || _resetStarted || !_server.IsConnected) return;

            var gm = GameManager.instance;
            if (gm == null || HeroController.instance == null || gm.IsInSceneTransition) return;
            if (_fightEndedInScene && ++_resetWaitFrames < MaxSceneExitWaitFrames) return;

            if (BossSceneHelper.EnterBoss(_resetBoss.SceneName, _resetDifficulty))
            {
                _resetStarted = true;
            }
        }

        // =====================================================================
        // Fights (ITelemetryConsumer, called from the physics tick)
        // =====================================================================

        public void OnEpisodeStart(EpisodeFileHeader header)
        {
            _lastSeenStatus = EpisodeStatus.InProgress;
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
        /// Blocks the main thread (and with it the game) until the agent sends its next Step or Reset.
        /// </summary>
        private void WaitForAgent()
        {
            _stepLength = 0;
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
