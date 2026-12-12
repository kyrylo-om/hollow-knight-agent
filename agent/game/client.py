"""
Client for TrainMod's agent protocol (message table: agent/README.md, game side: mods/TrainMod/AgentSession.cs).

    client = TrainClient(port=11451)
    client.connect()                                   # retries until the game listens, then handshakes
    header, frame = client.reset(boss_id=4)            # enter a boss; returns the fight's first frame
    result = client.step([ActionButtons.ATTACK] * 4)   # one mask per tick; returns those ticks' frames
    if result.status != EpisodeStatus.IN_PROGRESS: ...

While the client is connected, the game owns no time of its own during a fight: it waits for each step.
"""

from __future__ import annotations

import select
import socket
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from game.protocol import (
    ENVELOPE_STRUCT,
    EPISODE_END_STRUCT,
    EPISODE_START_STRUCT,
    ERROR_STRUCT,
    EXPECTED_MAGIC,
    FRAMES_STRUCT,
    HELLO_STRUCT,
    PROTOCOL_VERSION,
    RESET_BLOCKED_STRUCT,
    RESET_STRUCT,
    STEP_STRUCT,
    EpisodeHeader,
    EpisodeStatus,
    ErrorCode,
    Frame,
    MessageType,
    unpack_frames,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11451
MAX_STEP_TICKS = 255
RESET_HINT_SECONDS = 30.0  # A reset after a win waits for the game's own return to the Hall of Gods first


class ProtocolError(Exception):
    """The game sent something this client can't follow; the connection is unusable."""


class GameError(Exception):
    """An Error message from the game."""

    def __init__(self, seq: int, code: ErrorCode | int, text: str):
        super().__init__(f"{code.name if isinstance(code, ErrorCode) else code}: {text} (seq {seq})")
        self.seq = seq
        self.code = code
        self.text = text


@dataclass
class Hello:
    version: int
    fixed_clock: bool
    data_magic: int
    fixed_dt: float


@dataclass
class StepResult:
    frames: list[Frame]  # One per tick run; fewer than requested when the fight ended during the step
    status: EpisodeStatus  # IN_PROGRESS while the fight goes on


def _read_exact(sock: socket.socket, num_bytes: int) -> bytes:
    buf = bytearray(num_bytes)
    view = memoryview(buf)
    got = 0
    while got < num_bytes:
        n = sock.recv_into(view[got:])
        if n == 0:
            raise ConnectionError("TrainMod closed the connection")
        got += n
    return bytes(buf)


class TrainClient:
    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        self.host = host
        self.port = port
        self.sock: socket.socket | None = None
        self.hello: Hello | None = None
        self.header: EpisodeHeader | None = None  # Header of the current (or last) fight
        self.episode: int | None = None  # The game's id of the current (or last) fight
        self.status = EpisodeStatus.ABORTED  # Of the current fight; IN_PROGRESS between reset and its end
        self.held_mismatches = 0  # Ticks where the game saw other buttons than the ones sent
        self._seq = 0

    # =========================================================================
    # Connection
    # =========================================================================

    def connect(self, retry_interval: float = 1.0) -> Hello:
        """Connects (retrying until TrainMod listens) and exchanges Hello."""
        while True:
            try:
                sock = socket.create_connection((self.host, self.port))
                break
            except OSError:
                print(f"Waiting for TrainMod on {self.host}:{self.port}... (retrying in {retry_interval:.1f}s)")
                time.sleep(retry_interval)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = sock

        # The game accepts the connection at once but answers only while the knight is in a scene
        if not select.select([sock], [], [], 2.0)[0]:
            print("Waiting for the game's Hello: load a save file if the game is at the main menu...")
        msg_type, payload = self._read()
        if msg_type != MessageType.HELLO or len(payload) != HELLO_STRUCT.size:
            raise ProtocolError(f"Expected Hello from the game, got {msg_type} ({len(payload)} bytes)")
        version, fixed_clock, _, magic, fixed_dt = HELLO_STRUCT.unpack(payload)
        self.hello = Hello(version, bool(fixed_clock), magic, fixed_dt)
        if version != PROTOCOL_VERSION or magic != EXPECTED_MAGIC:
            raise ProtocolError(
                f"Game speaks protocol {version} / data 0x{magic:X}, "
                f"this client {PROTOCOL_VERSION} / 0x{EXPECTED_MAGIC:X}"
            )
        self._send(MessageType.HELLO, HELLO_STRUCT.pack(PROTOCOL_VERSION, 0, 0, EXPECTED_MAGIC, 0.0))

        if not self.hello.fixed_clock:
            warnings.warn("TrainMod's fixed clock is off (CoreMod menu): lockstep with the game is not exact")
        print(f"Connected to TrainMod on {self.host}:{self.port} (fixed_dt {fixed_dt:g} s)")
        return self.hello

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def __enter__(self) -> TrainClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # =========================================================================
    # Fights
    # =========================================================================

    def reset(self, boss_id: int | None, difficulty: int = 0) -> tuple[EpisodeHeader, Frame]:
        """
        Enters the boss (0 = Attuned, 1 = Ascended, 2 = Radiant) and returns the new fight's header and first frame.
        A fight still running is ended as Aborted. With boss_id None, waits for a fight entered by hand instead.
        """
        if boss_id is None:
            seq = 0
        else:
            seq = self._next_seq()
            self._send(MessageType.RESET, RESET_STRUCT.pack(seq, boss_id, difficulty))

        hint_at = None if boss_id is None else time.monotonic() + RESET_HINT_SECONDS
        while True:
            if hint_at is not None and not select.select([self.sock], [], [], max(hint_at - time.monotonic(), 0))[0]:
                print(f"No fight after {RESET_HINT_SECONDS:g} s: the game may still be finishing the last fight. "
                      "If it doesn't start, see ModLog.txt.")
                hint_at = None
            msg_type, payload = self._read()
            if msg_type == MessageType.RESET_BLOCKED:
                reason = payload[RESET_BLOCKED_STRUCT.size :].decode("utf-8", errors="replace")
                print(f"The game can't start the fight yet: {reason}")
                hint_at = None
            elif msg_type == MessageType.EPISODE_START:
                (self.episode,) = EPISODE_START_STRUCT.unpack_from(payload)
                self.header = EpisodeHeader.unpack(payload[EPISODE_START_STRUCT.size :])
                if self.header.magic != EXPECTED_MAGIC:
                    raise ProtocolError(f"Episode header magic 0x{self.header.magic:X}")
                self.status = EpisodeStatus.IN_PROGRESS
            elif msg_type == MessageType.FRAMES:
                reply_seq, episode, frames = self._unpack_frames(payload)
                if reply_seq != seq:
                    continue  # A fight entered by hand before the game read the reset; the reset ends it
                if episode != self.episode or len(frames) != 1:
                    raise ProtocolError(f"Reset reply for fight {episode} with {len(frames)} frames, "
                                        f"expected fight {self.episode} with 1")
                return self.header, frames[0]
            elif msg_type == MessageType.EPISODE_END:
                pass  # The fight the reset replaced
            else:
                self._unexpected(msg_type, payload)

    def step(self, masks: Sequence[int]) -> StepResult:
        """Runs one tick per button mask (ActionButtons) and returns the frames of those ticks."""
        if self.status != EpisodeStatus.IN_PROGRESS:
            raise RuntimeError("No fight is running: call reset() first")
        if not 1 <= len(masks) <= MAX_STEP_TICKS:
            raise ValueError(f"A step runs 1..{MAX_STEP_TICKS} ticks, got {len(masks)}")

        seq = self._next_seq()
        self._send(MessageType.STEP, STEP_STRUCT.pack(seq, len(masks)) + bytes(int(m) for m in masks))

        msg_type, payload = self._read()
        if msg_type != MessageType.FRAMES:
            self._unexpected(msg_type, payload)
        reply_seq, episode, frames = self._unpack_frames(payload)
        if reply_seq != seq or episode != self.episode:
            raise ProtocolError(f"Step {seq} of fight {self.episode} answered as step {reply_seq} of fight {episode}")
        self._check_held(masks, frames)

        if len(frames) == len(masks) and frames[-1].header.is_done == EpisodeStatus.IN_PROGRESS:
            return StepResult(frames, EpisodeStatus.IN_PROGRESS)

        # The fight ended during the step: EpisodeEnd follows
        msg_type, payload = self._read()
        if msg_type != MessageType.EPISODE_END:
            self._unexpected(msg_type, payload)
        episode, status = EPISODE_END_STRUCT.unpack(payload)
        if episode != self.episode:
            raise ProtocolError(f"EpisodeEnd for fight {episode} during fight {self.episode}")
        self.status = EpisodeStatus(status)
        return StepResult(frames, self.status)

    # =========================================================================
    # Messages
    # =========================================================================

    def _next_seq(self) -> int:
        self._seq = self._seq % 0xFFFFFFFF + 1  # 0 is reserved for fights the agent didn't ask for
        return self._seq

    def _send(self, msg_type: MessageType, payload: bytes) -> None:
        if self.sock is None:
            raise ConnectionError("Not connected to TrainMod")
        self.sock.sendall(ENVELOPE_STRUCT.pack(msg_type, len(payload)) + payload)

    def _read(self) -> tuple[MessageType | int, bytes]:
        if self.sock is None:
            raise ConnectionError("Not connected to TrainMod")
        msg_type, length = ENVELOPE_STRUCT.unpack(_read_exact(self.sock, ENVELOPE_STRUCT.size))
        payload = _read_exact(self.sock, length)
        try:
            return MessageType(msg_type), payload
        except ValueError:
            return msg_type, payload

    def _unpack_frames(self, payload: bytes) -> tuple[int, int, list[Frame]]:
        seq, episode, count = FRAMES_STRUCT.unpack_from(payload)
        return seq, episode, unpack_frames(payload, FRAMES_STRUCT.size, count)

    def _unexpected(self, msg_type: MessageType | int, payload: bytes) -> None:
        if msg_type == MessageType.ERROR:
            seq, code = ERROR_STRUCT.unpack_from(payload)
            text = payload[ERROR_STRUCT.size :].decode("utf-8", errors="replace")
            raise GameError(seq, ErrorCode(code) if code in ErrorCode._value2member_map_ else code, text)
        raise ProtocolError(f"Unexpected message {msg_type!r} ({len(payload)} bytes)")

    def _check_held(self, masks: Sequence[int], frames: list[Frame]) -> None:
        """frames[i] shows the buttons the game read for tick i, which should be masks[i]."""
        mismatches = sum(int(f.header.action_held) != int(m) for m, f in zip(masks, frames))
        if mismatches and not self.held_mismatches:
            frame = next(f for m, f in zip(masks, frames) if int(f.header.action_held) != int(m))
            warnings.warn(
                f"Game read other buttons than sent (frame {frame.header.frame_id}: {frame.header.action_held!r}); "
                "is a key held on the keyboard? Counted in held_mismatches from now on"
            )
        self.held_mismatches += mismatches
