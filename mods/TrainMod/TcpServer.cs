using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;

namespace TrainMod
{
    /// <summary>
    /// Message transport for one agent connection on 127.0.0.1. Everything runs on Unity's main thread:
    /// accepting and polling never block, reading a message blocks until it has fully arrived.
    /// A client that closes its socket (or dies) shows up as a failed read or send, never as a timeout.
    /// </summary>
    public class TcpServer : IDisposable
    {
        public const int DefaultPort = 11451;
        public const string PortArgument = "--hk-port";
        public const string PortEnvironmentVariable = "HK_AGENT_PORT";

        private readonly int _port;
        private TcpListener _listener;
        private Socket _client;

        private readonly byte[] _envelope = new byte[Protocol.EnvelopeSize];
        private byte[] _receiveBuffer = new byte[256];
        private readonly List<ArraySegment<byte>> _sendSegments = new List<ArraySegment<byte>>(2);

        public TcpServer(int port)
        {
            _port = port;
        }

        public int Port => _port;
        public bool IsRunning => _listener != null;
        public bool IsConnected => _client != null;

        /// <summary>
        /// The port from "--hk-port N" (or "--hk-port=N") on the game's command line, else HK_AGENT_PORT, else 11451.
        /// One port per game instance lets several instances train at once.
        /// </summary>
        public static int ResolvePort()
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
            {
                string value = null;
                if (args[i] == PortArgument && i + 1 < args.Length) value = args[i + 1];
                else if (args[i].StartsWith(PortArgument + "=")) value = args[i].Substring(PortArgument.Length + 1);
                if (value != null && int.TryParse(value, out int port)) return port;
            }

            string env = Environment.GetEnvironmentVariable(PortEnvironmentVariable);
            if (!string.IsNullOrEmpty(env) && int.TryParse(env, out int envPort)) return envPort;

            return DefaultPort;
        }

        public void Start()
        {
            if (IsRunning) return;
            try
            {
                _listener = new TcpListener(IPAddress.Loopback, _port);
                _listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                _listener.Start(1);
                Modding.Logger.Log($"[TrainMod.TcpServer] Listening on 127.0.0.1:{_port}");
            }
            catch (Exception ex)
            {
                _listener = null;
                Modding.Logger.LogError($"[TrainMod.TcpServer] Failed to listen on port {_port}: {ex}");
            }
        }

        /// <summary>Accepts a waiting connection without blocking. True when a new client was accepted.</summary>
        public bool TryAccept()
        {
            if (!IsRunning || IsConnected || !_listener.Pending()) return false;

            try
            {
                _client = _listener.AcceptSocket();
                _client.NoDelay = true;
                _client.ReceiveTimeout = 0; // Wait for the agent as long as it takes
                _client.SendTimeout = 0;
                Modding.Logger.Log($"[TrainMod.TcpServer] Client connected from {_client.RemoteEndPoint}.");
                return true;
            }
            catch (Exception ex)
            {
                Modding.Logger.LogError($"[TrainMod.TcpServer] Error accepting client: {ex}");
                Disconnect();
                return false;
            }
        }

        /// <summary>
        /// True when a message has started to arrive, or the client has closed the connection (the next read fails).
        /// Never blocks.
        /// </summary>
        public bool HasIncoming()
        {
            if (!IsConnected) return false;
            try
            {
                return _client.Poll(0, SelectMode.SelectRead);
            }
            catch (Exception)
            {
                return true; // Let the read report the failure
            }
        }

        /// <summary>
        /// Blocks until a whole message has arrived. False when the client disconnected or sent a broken envelope
        /// (the connection is closed then). The payload stays valid until the next read.
        /// </summary>
        public bool ReadMessage(out MessageType type, out byte[] payload, out int length)
        {
            type = 0;
            payload = _receiveBuffer;
            length = 0;
            if (!IsConnected) return false;

            if (!ReceiveExact(_envelope, Protocol.EnvelopeSize)) return false;
            type = (MessageType)_envelope[0];
            length = (int)BitConverter.ToUInt32(_envelope, 1);
            if (length < 0 || length > Protocol.MaxPayload)
            {
                Modding.Logger.LogError($"[TrainMod.TcpServer] Message {type} claims {length} bytes; closing the connection.");
                Disconnect();
                return false;
            }

            if (_receiveBuffer.Length < length) _receiveBuffer = new byte[Math.Max(length, _receiveBuffer.Length * 2)];
            payload = _receiveBuffer;
            return ReceiveExact(_receiveBuffer, length);
        }

        /// <summary>Sends one message as a single write. False (and disconnected) when the client is gone.</summary>
        public bool Send(MessageType type, PayloadBuilder payload)
        {
            if (!IsConnected) return false;

            _envelope[0] = (byte)type;
            uint length = (uint)payload.Length;
            for (int i = 0; i < 4; i++) _envelope[1 + i] = (byte)(length >> (8 * i));

            _sendSegments.Clear();
            _sendSegments.Add(new ArraySegment<byte>(_envelope, 0, Protocol.EnvelopeSize));
            if (payload.Length > 0) _sendSegments.Add(new ArraySegment<byte>(payload.Buffer, 0, payload.Length));

            try
            {
                int total = Protocol.EnvelopeSize + payload.Length;
                int sent = _client.Send(_sendSegments);
                if (sent != total) throw new SocketException((int)SocketError.MessageSize);
                return true;
            }
            catch (Exception ex)
            {
                Modding.Logger.LogWarn($"[TrainMod.TcpServer] Failed to send {type}: {ex.Message}");
                Disconnect();
                return false;
            }
        }

        public void Disconnect()
        {
            if (_client == null) return;
            try { _client.Close(); } catch { }
            _client = null;
            Modding.Logger.Log("[TrainMod.TcpServer] Client disconnected.");
        }

        public void Dispose()
        {
            Disconnect();
            if (_listener != null)
            {
                try { _listener.Stop(); } catch { }
                _listener = null;
                Modding.Logger.Log("[TrainMod.TcpServer] Server stopped.");
            }
        }

        private bool ReceiveExact(byte[] buffer, int count)
        {
            int received = 0;
            try
            {
                while (received < count)
                {
                    int read = _client.Receive(buffer, received, count - received, SocketFlags.None);
                    if (read <= 0)
                    {
                        Disconnect();
                        return false;
                    }
                    received += read;
                }
                return true;
            }
            catch (Exception ex)
            {
                Modding.Logger.LogWarn($"[TrainMod.TcpServer] Receive failed: {ex.Message}");
                Disconnect();
                return false;
            }
        }
    }
}
