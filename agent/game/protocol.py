"""
Binary protocol definition matching Hollow Knight telemetry structs.
All binary structures use little-endian byte ordering (<) with Pack = 1.
"""

from __future__ import annotations

import struct
import warnings
from collections.abc import Iterator
from dataclasses import astuple, dataclass, replace
from enum import IntEnum, IntFlag


# Enums and Flags
class ActionButtons(IntFlag):
    NONE = 0
    JUMP = 1 << 0
    ATTACK = 1 << 1
    DASH = 1 << 2
    QUICK_CAST = 1 << 3
    LEFT = 1 << 4
    RIGHT = 1 << 5
    UP = 1 << 6
    DOWN = 1 << 7


class KnightFlags(IntFlag):
    NONE = 0
    ON_GROUND = 1 << 0
    TOUCHING_WALL = 1 << 1
    WALL_SLIDING = 1 << 2
    IS_DASHING = 1 << 3
    IS_INVULNERABLE = 1 << 4
    CAN_DOUBLE_JUMP = 1 << 5
    CAN_DASH = 1 << 6
    CAN_ATTACK = 1 << 7
    IS_FOCUSING = 1 << 8
    IS_RECOILING = 1 << 9
    IS_ATTACKING = 1 << 10
    IS_CASTING = 1 << 11
    IS_SHADOW_DASHING = 1 << 12
    CAN_CAST = 1 << 13


class FrameFlags(IntFlag):
    NONE = 0
    BOSS_FACING_RIGHT = 1 << 0
    KNIGHT_FACING_RIGHT = 1 << 1
    BOSS_INVULNERABLE = 1 << 2
    BOSS_HIT = 1 << 3
    KNIGHT_HIT = 1 << 4


class EntityFlags(IntFlag):
    NONE = 0
    FACING_RIGHT = 1 << 0
    INVULNERABLE = 1 << 1
    DAMAGES_KNIGHT = 1 << 2


class EntityType(IntEnum):
    UNKNOWN = 0
    PROJECTILE = 1
    HAZARD = 2
    MINION = 3
    SHOCKWAVE = 4

    @classmethod
    def _missing_(cls, value):
        return cls.UNKNOWN


class EpisodeStatus(IntEnum):
    IN_PROGRESS = 0
    KNIGHT_DIED = 1
    BOSS_DEFEATED = 2
    ABORTED = 3


BOSS_NAMES = {
    0: "Unknown",
    1: "Gruz Mother",
    2: "Vengefly King",
    3: "Brooding Mawlek",
    4: "False Knight",
    5: "Failed Champion",
    6: "Hornet Protector",
    7: "Hornet Sentinel",
    8: "Massive Moss Charger",
    9: "Flukemarm",
    10: "Mantis Lords",
    11: "Sisters of Battle",
    12: "Oblobbles",
    13: "Hive Knight",
    14: "Broken Vessel",
    15: "Lost Kin",
    16: "Nosk",
    17: "Winged Nosk",
    18: "The Collector",
    19: "God Tamer",
    20: "Crystal Guardian",
    21: "Enraged Guardian",
    22: "Uumuu",
    23: "Traitor Lord",
    24: "Grey Prince Zote",
    25: "Soul Warrior",
    26: "Soul Master",
    27: "Soul Tyrant",
    28: "Dung Defender",
    29: "White Defender",
    30: "Watcher Knights",
    31: "No Eyes",
    32: "Marmu",
    33: "Galien",
    34: "Markoth",
    35: "Xero",
    36: "Gorb",
    37: "Elder Hu",
    38: "Oro & Mato",
    39: "Paintmaster Sheo",
    40: "Great Nailsage Sly",
    41: "Pure Vessel",
    42: "Grimm",
    43: "Nightmare King Grimm",
    44: "Absolute Radiance",
}

FRAME_DT = 0.02  # Seconds per recorded frame (50 Hz)


def flag_names(flags: IntFlag) -> str:
    return " | ".join(flag.name for flag in flags) or "None"


# Struct Formats & Dataclasses

# HKDATA05: entities follow CoreMod's EntityCollector; HKDATA04 files share the layout and are converted on read
EXPECTED_MAGIC = 0x3530415441444B48  # "HKDATA05" in ASCII little-endian
LEGACY_MAGIC_V4 = 0x3430415441444B48  # "HKDATA04" in ASCII little-endian
LEGACY_MAGIC_V3 = 0x3330415441444B48  # "HKDATA03" in ASCII little-endian

# 1. EpisodeFileHeader: 40 bytes (<Q 6f BBBB i)
# Magic (8), ArenaMinX (4), ArenaMaxX (4), ArenaMinY (4), ArenaMaxY (4),
# KnightBoundWidth (4), KnightBoundHeight (4),
# BossId (1), BossDifficulty (1), NailDamage (1), MaxHealth (1), Reserved (4)
HEADER_STRUCT = struct.Struct("<Q 6f BBBB i")
LEGACY_HEADER_STRUCT = struct.Struct("<Q 4f BBBB i")  # 32 bytes

# 2. FrameDataHeader: 88 bytes
# Offsets 0..71: I (4) + 9f (36) + 4f (16) + i (4) + 3f (12) = 72B
# Offsets 72..77: 3H (6B)
# Offsets 78..85: 8B (8B)
# Offsets 86..87: H (2B)
FRAME_STRUCT = struct.Struct("<I 13f i 3f 3H 8B H")
LEGACY_FRAME_STRUCT = struct.Struct("<I 12f i 3f 3H 8B H")  # 84 bytes

# 3. EntityData: 40 bytes
# Offsets 0..31: 8f (32B)
# Offsets 32..35: 2h (4B)
# Offsets 36..37: 2B (2B)
# Offsets 38..39: H (2B)
ENTITY_STRUCT = struct.Struct("<8f 2h 2B H")

assert HEADER_STRUCT.size == 40
assert LEGACY_HEADER_STRUCT.size == 32
assert FRAME_STRUCT.size == 88
assert LEGACY_FRAME_STRUCT.size == 84
assert ENTITY_STRUCT.size == 40


# Agent protocol (must match mods/TrainMod/Messages.cs). Every message is an envelope
# [u8 type][u32 payload length] followed by the payload. Message table: agent/README.md.

PROTOCOL_VERSION = 2


class MessageType(IntEnum):
    HELLO = 1  # Both directions
    EPISODE_START = 2  # Game -> agent
    FRAMES = 3
    EPISODE_END = 4
    ERROR = 5
    RESET_BLOCKED = 6  # Game -> agent: why a reset can't start yet; it still waits
    STEP = 16  # Agent -> game
    RESET = 17


class ErrorCode(IntEnum):
    BAD_MESSAGE = 1  # The game disconnects after sending it
    VERSION_MISMATCH = 2  # The game disconnects after sending it
    UNKNOWN_BOSS = 3
    NO_EPISODE = 4


ENVELOPE_STRUCT = struct.Struct("<B I")
HELLO_STRUCT = struct.Struct("<H B B Q f")  # version, fixed_clock, reserved, data magic, fixed_dt
EPISODE_START_STRUCT = struct.Struct("<I")  # episode, then the 40-byte EpisodeFileHeader
FRAMES_STRUCT = struct.Struct("<I I B")  # seq, episode, n, then n x (FrameDataHeader + entities)
EPISODE_END_STRUCT = struct.Struct("<I B")  # episode, EpisodeStatus
ERROR_STRUCT = struct.Struct("<I B")  # seq, ErrorCode, then UTF-8 text
RESET_BLOCKED_STRUCT = struct.Struct("<I")  # seq of the Reset, then UTF-8 reason
STEP_STRUCT = struct.Struct("<I B")  # seq, n, then n button masks (ActionButtons)
RESET_STRUCT = struct.Struct("<I B B")  # seq, boss id, difficulty

assert ENVELOPE_STRUCT.size == 5
assert HELLO_STRUCT.size == 16
assert FRAMES_STRUCT.size == 9
assert EPISODE_END_STRUCT.size == 5
assert ERROR_STRUCT.size == 5
assert STEP_STRUCT.size == 5
assert RESET_STRUCT.size == 6


# Dataclass fields are declared in struct order, so unpack is cls(*values)
# and __post_init__ turns the raw integers into enums.


@dataclass
class EpisodeHeader:
    magic: int
    arena_min_x: float
    arena_max_x: float
    arena_min_y: float
    arena_max_y: float
    knight_bound_width: float
    knight_bound_height: float
    boss_id: int
    boss_difficulty: int
    nail_damage: int
    max_health: int
    reserved: int

    @property
    def boss_name(self) -> str:
        return BOSS_NAMES.get(self.boss_id, f"Boss_{self.boss_id}")

    @property
    def difficulty_name(self) -> str:
        return (
            ["Attuned", "Ascended", "Radiant"][self.boss_difficulty]
            if self.boss_difficulty in (0, 1, 2)
            else str(self.boss_difficulty)
        )

    def pack(self) -> bytes:
        return HEADER_STRUCT.pack(*astuple(self))

    @classmethod
    def unpack(cls, buffer: bytes) -> EpisodeHeader:
        return cls(*HEADER_STRUCT.unpack_from(buffer))


@dataclass
class EntityData:
    x: float
    y: float
    vx: float
    vy: float
    bound_width: float
    bound_height: float
    rotation: float
    progress: float
    entity_id: int
    hp: int
    kind: EntityType
    flags: EntityFlags
    reserved: int

    def __post_init__(self):
        self.kind = EntityType(self.kind)
        self.flags = EntityFlags(self.flags)

    def pack(self) -> bytes:
        return ENTITY_STRUCT.pack(*astuple(self))


@dataclass
class FrameDataHeader:
    frame_id: int
    knight_x: float
    knight_y: float
    knight_vx: float
    knight_vy: float
    nail_cooldown: float
    dash_cooldown: float
    shadow_dash_cooldown: float
    invuln_remaining: float
    focus_progress: float
    boss_x: float
    boss_y: float
    boss_vx: float
    boss_vy: float
    boss_hp: int
    fsm_state_time: float
    boss_bound_width: float
    boss_bound_height: float
    knight_flags: KnightFlags
    boss_fsm_state: int
    prev_fsm_state: int
    knight_hp: int
    knight_mp: int
    knight_mp_reserve: int
    is_done: EpisodeStatus
    entity_count: int
    flags: FrameFlags
    action_pressed: ActionButtons
    action_held: ActionButtons
    reserved: int

    def __post_init__(self):
        self.knight_flags = KnightFlags(self.knight_flags)
        self.is_done = EpisodeStatus(self.is_done)  # Raises on an unknown status
        self.flags = FrameFlags(self.flags)
        self.action_pressed = ActionButtons(self.action_pressed)
        self.action_held = ActionButtons(self.action_held)

    def pack(self) -> bytes:
        return FRAME_STRUCT.pack(*astuple(self))

    @classmethod
    def unpack(cls, buffer: bytes) -> FrameDataHeader:
        return cls(*FRAME_STRUCT.unpack_from(buffer))

    @classmethod
    def unpack_legacy_v3(cls, buffer: bytes) -> FrameDataHeader:
        (
            frame_id,
            kx,
            ky,
            kvx,
            kvy,
            nail_cd,
            dash_cd,
            invuln,
            focus,
            bx,
            by,
            bvx,
            bvy,
            boss_hp,
            fsm_time,
            bbw,
            bbh,
            k_flags,
            b_fsm,
            prev_fsm,
            khp,
            kmp,
            kmp_res,
            is_done,
            ent_count,
            flags,
            act_pressed,
            act_held,
            res,
        ) = LEGACY_FRAME_STRUCT.unpack(buffer[:84])

        return cls(
            frame_id=frame_id,
            knight_x=kx,
            knight_y=ky,
            knight_vx=kvx,
            knight_vy=kvy,
            nail_cooldown=nail_cd,
            dash_cooldown=dash_cd,
            shadow_dash_cooldown=0.0,
            invuln_remaining=invuln,
            focus_progress=focus,
            boss_x=bx,
            boss_y=by,
            boss_vx=bvx,
            boss_vy=bvy,
            boss_hp=boss_hp,
            fsm_state_time=fsm_time,
            boss_bound_width=bbw,
            boss_bound_height=bbh,
            knight_flags=KnightFlags(k_flags),
            boss_fsm_state=b_fsm,
            prev_fsm_state=prev_fsm,
            knight_hp=khp,
            knight_mp=kmp,
            knight_mp_reserve=kmp_res,
            is_done=EpisodeStatus(is_done)
            if is_done in EpisodeStatus._value2member_map_
            else EpisodeStatus.IN_PROGRESS,
            entity_count=ent_count,
            flags=FrameFlags(flags),
            action_pressed=ActionButtons(act_pressed),
            action_held=ActionButtons(act_held),
            reserved=res,
        )


@dataclass
class Frame:
    header: FrameDataHeader
    entities: list[EntityData]


def unpack_frames(buffer: bytes, offset: int, count: int) -> list[Frame]:
    """Parses count frames (header + entities each) packed back to back; the buffer must end with the last one."""
    frames = []
    for _ in range(count):
        header = FrameDataHeader.unpack(buffer[offset : offset + FRAME_STRUCT.size])
        offset += FRAME_STRUCT.size
        end = offset + header.entity_count * ENTITY_STRUCT.size
        entities = [EntityData(*values) for values in ENTITY_STRUCT.iter_unpack(buffer[offset:end])]
        frames.append(Frame(header=header, entities=entities))
        offset = end
    if offset != len(buffer):
        raise ValueError(f"Frames payload has {len(buffer) - offset} bytes left after {count} frames")
    return frames


# Stream / File Reader and Writer


class EpisodeReader:
    """Reads binary episode recordings saved by RecordMod."""

    @staticmethod
    def _read_header(f, filepath: str) -> tuple[EpisodeHeader, bool]:
        """Reads the EpisodeHeader and detects the HKDATA04/05 layout vs legacy HKDATA03."""
        magic_bytes = f.read(8)
        if len(magic_bytes) < 8:
            raise ValueError(f"{filepath}: file too small for header: {len(magic_bytes)} bytes")

        magic = struct.unpack("<Q", magic_bytes)[0]
        if magic == LEGACY_MAGIC_V3:
            rest = f.read(LEGACY_HEADER_STRUCT.size - 8)
            (
                magic,
                min_x,
                max_x,
                min_y,
                max_y,
                boss_id,
                boss_diff,
                nail_dmg,
                max_hp,
                res,
            ) = LEGACY_HEADER_STRUCT.unpack(magic_bytes + rest)
            header = EpisodeHeader(
                magic=magic,
                arena_min_x=min_x,
                arena_max_x=max_x,
                arena_min_y=min_y,
                arena_max_y=max_y,
                knight_bound_width=0.6,
                knight_bound_height=1.0,
                boss_id=boss_id,
                boss_difficulty=boss_diff,
                nail_damage=nail_dmg,
                max_health=max_hp,
                reserved=res,
            )
            return header, True

        if magic in (EXPECTED_MAGIC, LEGACY_MAGIC_V4):
            rest = f.read(HEADER_STRUCT.size - 8)
            header = EpisodeHeader.unpack(magic_bytes + rest)
            return header, False

        raise ValueError(
            f"{filepath}: bad magic 0x{magic:X} "
            f"(expected 0x{EXPECTED_MAGIC:X}, 0x{LEGACY_MAGIC_V4:X} or 0x{LEGACY_MAGIC_V3:X})"
        )

    @staticmethod
    def _read_frame(f, filepath: str, is_legacy: bool = False) -> Frame | None:
        """Reads one frame; returns None at EOF and drops a truncated final frame with a warning."""
        frame_size = LEGACY_FRAME_STRUCT.size if is_legacy else FRAME_STRUCT.size
        frame_bytes = f.read(frame_size)
        if not frame_bytes:
            return None
        if len(frame_bytes) < frame_size:
            warnings.warn(f"{filepath}: dropped truncated final frame header")
            return None

        fh = (
            FrameDataHeader.unpack_legacy_v3(frame_bytes)
            if is_legacy
            else FrameDataHeader.unpack(frame_bytes)
        )

        ent_bytes = f.read(fh.entity_count * ENTITY_STRUCT.size)
        if len(ent_bytes) < fh.entity_count * ENTITY_STRUCT.size:
            warnings.warn(f"{filepath}: dropped final frame {fh.frame_id} with truncated entities")
            return None
        entities = [EntityData(*values) for values in ENTITY_STRUCT.iter_unpack(ent_bytes)]
        return Frame(header=fh, entities=entities)

    @staticmethod
    def read_file(filepath: str) -> tuple[EpisodeHeader, list[Frame]]:
        with open(filepath, "rb") as f:
            header, is_legacy = EpisodeReader._read_header(f, filepath)

            frames: list[Frame] = []
            while (frame := EpisodeReader._read_frame(f, filepath, is_legacy)) is not None:
                frames.append(frame)

        if header.magic != EXPECTED_MAGIC:
            _convert_old_entities(header, frames)
            header.magic = EXPECTED_MAGIC  # The episode now reads as HKDATA05, also once written back
        return header, frames

    @staticmethod
    def iterate_file(filepath: str) -> Iterator[tuple[EpisodeHeader, Frame]]:
        """Memory-efficient generator yielding one frame at a time. HKDATA05 only: read older files with read_file."""
        with open(filepath, "rb") as f:
            header, is_legacy = EpisodeReader._read_header(f, filepath)
            if header.magic != EXPECTED_MAGIC:
                raise ValueError(f"{filepath}: entities of format 0x{header.magic:X} need read_file to be converted")

            while (frame := EpisodeReader._read_frame(f, filepath, is_legacy)) is not None:
                yield header, frame


# CoreMod's EntityCollector.ArenaMargin
ARENA_MARGIN = 2.0


def _convert_old_entities(header: EpisodeHeader, frames: list[Frame]) -> None:
    """Brings entities recorded before HKDATA05 to EntityCollector's rules, as far as the recorded fields allow.

    Warnings are dropped: they carried an estimated countdown, not the time since the warning began. Hazards out of
    the arena are dropped. Kinds come from components: health makes a minion, a physics body a projectile (the old
    rules recorded a velocity only from a physics body), anything else a hazard. Hazards without a physics body get
    their velocity from their movement since the previous frame, as EntityCollector measures it.
    """
    physics = {e.entity_id for frame in frames for e in frame.entities if (e.vx, e.vy) != (0.0, 0.0)}
    previous: dict[int, tuple[int, float, float]] = {}  # entity id -> (frame id, x, y) of the last kept entity

    for frame in frames:
        frame_id = frame.header.frame_id
        kept = []
        for e in frame.entities:
            if not e.flags & EntityFlags.DAMAGES_KNIGHT:
                continue
            if (
                e.x + e.bound_width < header.arena_min_x - ARENA_MARGIN
                or e.x - e.bound_width > header.arena_max_x + ARENA_MARGIN
                or e.y + e.bound_height < header.arena_min_y - ARENA_MARGIN
                or e.y - e.bound_height > header.arena_max_y + ARENA_MARGIN
            ):
                continue

            vx, vy = e.vx, e.vy
            last = previous.get(e.entity_id)
            if e.entity_id not in physics and last is not None and last[0] == frame_id - 1:
                vx, vy = (e.x - last[1]) / FRAME_DT, (e.y - last[2]) / FRAME_DT
            flags = e.flags | EntityFlags.FACING_RIGHT if vx > 0.05 else e.flags
            kind = (
                EntityType.MINION
                if e.hp > 0
                else EntityType.PROJECTILE
                if e.entity_id in physics
                else EntityType.HAZARD
            )
            kept.append(replace(e, vx=vx, vy=vy, kind=kind, flags=flags, progress=0.0))

        previous = {e.entity_id: (frame_id, e.x, e.y) for e in kept}
        frame.entities = kept
        frame.header.entity_count = len(kept)


def write_episode(filepath, header: EpisodeHeader, frames: list[Frame]) -> None:
    """Writes a fight in RecordMod's file format, so EpisodeReader and the tools read it like a recording."""
    with open(filepath, "wb") as f:
        f.write(header.pack())
        for frame in frames:
            f.write(frame.header.pack())
            f.write(b"".join(entity.pack() for entity in frame.entities))
