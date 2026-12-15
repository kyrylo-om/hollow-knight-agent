"""Unit tests for binary telemetry structs, episode I/O, and frame unpacking."""

from __future__ import annotations

import struct
import tempfile
import unittest
import warnings
from pathlib import Path

from game.protocol import (
    ENTITY_STRUCT,
    EXPECTED_MAGIC,
    FRAME_STRUCT,
    HEADER_STRUCT,
    ActionButtons,
    EntityData,
    EntityFlags,
    EntityType,
    EpisodeHeader,
    EpisodeReader,
    EpisodeStatus,
    Frame,
    FrameDataHeader,
    FrameFlags,
    KnightFlags,
    unpack_frames,
    write_episode,
)


def make_header(boss_id: int = 4) -> EpisodeHeader:
    return EpisodeHeader(
        magic=EXPECTED_MAGIC,
        arena_min_x=10.5,
        arena_max_x=46.0,
        arena_min_y=26.0,
        arena_max_y=43.0,
        knight_bound_width=0.25,
        knight_bound_height=0.625,
        boss_id=boss_id,
        boss_difficulty=0,
        nail_damage=21,
        max_health=9,
        reserved=0,
    )


def make_entity(entity_id: int = 101, x: float = 20.0, y: float = 28.0) -> EntityData:
    return EntityData(
        x=x,
        y=y,
        vx=-6.5,
        vy=-2.0,
        bound_width=0.5,
        bound_height=0.25,
        rotation=45.0,
        progress=0.25,
        entity_id=entity_id,
        hp=0,
        kind=EntityType.PROJECTILE,
        flags=EntityFlags.DAMAGES_KNIGHT,
        reserved=0,
    )


def make_frame(
    frame_id: int,
    *,
    boss_id: int = 4,
    boss_hp: int = 260,
    knight_hp: int = 9,
    is_done: EpisodeStatus = EpisodeStatus.IN_PROGRESS,
    held: ActionButtons = ActionButtons.NONE,
    pressed: ActionButtons = ActionButtons.NONE,
    entities: list[EntityData] | None = None,
    fsm_state_id: int = 1,
) -> Frame:
    ents = entities or []
    hdr = FrameDataHeader(
        frame_id=frame_id,
        knight_x=18.0 + 0.125 * frame_id,
        knight_y=27.0,
        knight_vx=3.0,
        knight_vy=0.0,
        nail_cooldown=0.125,
        dash_cooldown=0.0,
        shadow_dash_cooldown=0.5,
        invuln_remaining=0.0,
        focus_progress=0.0,
        boss_x=30.0,
        boss_y=28.5,
        boss_vx=-2.0,
        boss_vy=0.0,
        boss_hp=boss_hp,
        fsm_state_time=0.5,
        boss_bound_width=1.75,
        boss_bound_height=2.25,
        knight_flags=KnightFlags.ON_GROUND | KnightFlags.CAN_DASH | KnightFlags.CAN_ATTACK | KnightFlags.CAN_CAST,
        boss_fsm_state=(boss_id << 8) | fsm_state_id,
        prev_fsm_state=(boss_id << 8) | 1,
        knight_hp=knight_hp,
        knight_mp=66,
        knight_mp_reserve=1,
        is_done=is_done,
        entity_count=len(ents),
        flags=FrameFlags.KNIGHT_FACING_RIGHT,
        action_pressed=pressed,
        action_held=held,
        reserved=0,
    )
    return Frame(header=hdr, entities=ents)


class TestProtocol(unittest.TestCase):
    def test_struct_round_trip(self):
        header = make_header()
        raw_h = header.pack()
        self.assertEqual(len(raw_h), HEADER_STRUCT.size)
        self.assertEqual(EpisodeHeader.unpack(raw_h), header)

        ent = make_entity()
        raw_e = ent.pack()
        self.assertEqual(len(raw_e), ENTITY_STRUCT.size)
        self.assertEqual(EntityData(*ENTITY_STRUCT.unpack(raw_e)), ent)

        frame = make_frame(7, held=ActionButtons.RIGHT | ActionButtons.ATTACK, pressed=ActionButtons.ATTACK, entities=[ent])
        raw_f = frame.header.pack()
        self.assertEqual(len(raw_f), FRAME_STRUCT.size)
        self.assertEqual(FrameDataHeader.unpack(raw_f), frame.header)

    def test_write_and_read_episode(self):
        header = make_header()
        frames = [
            make_frame(0, entities=[make_entity(1, 22.0, 29.0)]),
            make_frame(1, held=ActionButtons.JUMP, pressed=ActionButtons.JUMP, entities=[make_entity(1, 21.0, 28.0), make_entity(2, 25.0, 30.0)]),
            make_frame(2, boss_hp=0, is_done=EpisodeStatus.BOSS_DEFEATED),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.bin"
            write_episode(path, header, frames)

            read_hdr, read_frames = EpisodeReader.read_file(str(path))
            self.assertEqual(read_hdr, header)
            self.assertEqual(len(read_frames), len(frames))
            for expected, actual in zip(frames, read_frames):
                self.assertEqual(actual.header.frame_id, expected.header.frame_id)
                self.assertEqual(actual.header.is_done, expected.header.is_done)
                self.assertEqual(actual.header.action_held, expected.header.action_held)
                self.assertEqual(len(actual.entities), len(expected.entities))

            iterated = list(EpisodeReader.iterate_file(str(path)))
            self.assertEqual(len(iterated), len(frames))

    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.bin"
            bad_header = struct.pack("<Q", 0x3430415441444B48) + b"\x00" * (HEADER_STRUCT.size - 8)
            path.write_bytes(bad_header)
            with self.assertRaises(ValueError):
                EpisodeReader.read_file(str(path))

    def test_truncated_final_frame_dropped_with_warning(self):
        header = make_header()
        frames = [make_frame(0), make_frame(1)]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trunc.bin"
            write_episode(path, header, frames)
            # Append a partial frame header
            with open(path, "ab") as f:
                f.write(b"\x00" * 20)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, read_frames = EpisodeReader.read_file(str(path))

            self.assertEqual(len(read_frames), 2)
            self.assertTrue(any("truncated" in str(w.message) for w in caught))

    def test_unpack_frames_round_trip_and_trailing_bytes(self):
        frames = [make_frame(0, entities=[make_entity(5)]), make_frame(1)]
        payload = b"".join(f.header.pack() + b"".join(e.pack() for e in f.entities) for f in frames)

        parsed = unpack_frames(payload, 0, len(frames))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(len(parsed[0].entities), 1)
        self.assertEqual(parsed[0].entities[0].entity_id, 5)

        with self.assertRaises(ValueError):
            unpack_frames(payload + b"\x01", 0, len(frames))


if __name__ == "__main__":
    unittest.main()
