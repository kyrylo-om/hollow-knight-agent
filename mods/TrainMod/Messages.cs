using System;
using System.Text;
using CoreMod;

namespace TrainMod
{
    /// <summary>
    /// Agent protocol (must match agent/game/protocol.py). Every message is an envelope
    /// [u8 type][u32 payload length] followed by the payload; everything is little-endian.
    /// </summary>
    public static class Protocol
    {
        public const ushort Version = 2;
        public const int EnvelopeSize = 5;
        public const int MaxPayload = 1 << 20; // Larger lengths mean a broken stream

        // Payload sizes of the fixed-size messages
        public const int HelloSize = 16;     // u16 version, u8 fixed_clock, u8 reserved, u64 data_magic, f32 fixed_dt
        public const int StepHeaderSize = 5; // u32 seq, u8 n, then n button masks
        public const int ResetSize = 6;      // u32 seq, u8 boss_id, u8 difficulty
        public const int FramesHeaderSize = 9; // u32 seq, u32 episode, u8 n, then n x (FrameDataHeader + entities)
    }

    public enum MessageType : byte
    {
        // Both directions
        Hello = 1,

        // Game -> agent
        EpisodeStart = 2, // u32 episode, EpisodeFileHeader
        Frames = 3,       // reply to Step and Reset
        EpisodeEnd = 4,   // u32 episode, u8 EpisodeStatus
        Error = 5,        // u32 seq, u8 ErrorCode, UTF-8 text
        ResetBlocked = 6, // u32 seq of the Reset, UTF-8 reason; the reset still waits

        // Agent -> game
        Step = 16,
        Reset = 17,
    }

    public enum ErrorCode : byte
    {
        BadMessage = 1,      // Unknown type, wrong size or a message out of order; the game disconnects
        VersionMismatch = 2, // Hello with another protocol version or data format; the game disconnects
        UnknownBoss = 3,     // Reset with a boss id that isn't in BossRegistry
        NoEpisode = 4,       // Step while the agent has no fight running
    }

    /// <summary>
    /// Growable byte buffer for building one message payload.
    /// </summary>
    public sealed class PayloadBuilder
    {
        private byte[] _buffer = new byte[4096];

        public int Length { get; private set; }
        public byte[] Buffer => _buffer;

        public void Clear() => Length = 0;

        public void WriteByte(byte value)
        {
            Reserve(1);
            _buffer[Length++] = value;
        }

        public void WriteUInt16(ushort value)
        {
            Reserve(2);
            _buffer[Length++] = (byte)value;
            _buffer[Length++] = (byte)(value >> 8);
        }

        public void WriteUInt32(uint value)
        {
            Reserve(4);
            for (int i = 0; i < 4; i++) _buffer[Length++] = (byte)(value >> (8 * i));
        }

        public void WriteUInt64(ulong value)
        {
            Reserve(8);
            for (int i = 0; i < 8; i++) _buffer[Length++] = (byte)(value >> (8 * i));
        }

        public void WriteFloat(float value) => WriteUInt32(BitConverter.ToUInt32(BitConverter.GetBytes(value), 0));

        public void WriteText(string text)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            Reserve(bytes.Length);
            Array.Copy(bytes, 0, _buffer, Length, bytes.Length);
            Length += bytes.Length;
        }

        /// <summary>Copies an unmanaged struct byte for byte (Pack = 1 layouts from Telemetry.cs).</summary>
        public unsafe void WriteStruct<T>(in T value) where T : unmanaged
        {
            Reserve(sizeof(T));
            fixed (byte* dest = &_buffer[Length])
            fixed (T* src = &value)
            {
                System.Buffer.MemoryCopy(src, dest, sizeof(T), sizeof(T));
            }
            Length += sizeof(T);
        }

        public unsafe void WriteEntities(EntityData[] entities, int count)
        {
            int bytes = count * sizeof(EntityData);
            if (bytes == 0) return;
            Reserve(bytes);
            fixed (byte* dest = &_buffer[Length])
            fixed (EntityData* src = entities)
            {
                System.Buffer.MemoryCopy(src, dest, bytes, bytes);
            }
            Length += bytes;
        }

        /// <summary>Overwrites one byte written earlier (the frame count of a Frames message).</summary>
        public void SetByte(int offset, byte value) => _buffer[offset] = value;

        private void Reserve(int extra)
        {
            if (Length + extra <= _buffer.Length) return;
            Array.Resize(ref _buffer, Math.Max(_buffer.Length * 2, Length + extra));
        }
    }
}
