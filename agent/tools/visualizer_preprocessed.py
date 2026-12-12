#!/usr/bin/env python3
"""
Hollow Knight Preprocessed Telemetry Visualizer (Qt6 Desktop Application).

Visualizes ONLY the data produced by preprocess.py (observations, action labels, FSM states,
critic features, and episode metadata) instead of explicitly parsing raw binary telemetry.

Supports:
- Preprocessed numpy dataset files (.npz) containing train/val arrays
- Preprocessor output directories containing train.npz and preprocessor.json
- Direct .bin episode recordings processed entirely through preprocess.py's Preprocessor
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset.preprocess import (
    BOSS_FEATURES,
    CRITIC_EXTRA_FEATURES,
    FEATURES,
    KNIGHT_FEATURES,
    PreprocessConfig,
    Preprocessor,
)
from game.boss_states import fsm_state_names
from game.protocol import ActionButtons, EpisodeStatus
from paths import PROCESSED_DIR, RECORDINGS_DIR, find

# Friendly boss names mapping
BOSS_NAMES = {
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

# ActionButtons bit names in order of bit 0 to 7
ACTION_NAMES = [
    "JUMP",
    "ATTACK",
    "DASH",
    "CAST_FOCUS",
    "LEFT",
    "RIGHT",
    "UP",
    "DOWN",
]

OUTCOME_NAMES = {
    int(EpisodeStatus.IN_PROGRESS): "IN_PROGRESS",
    int(EpisodeStatus.BOSS_DEFEATED): "BOSS_DEFEATED",
    int(EpisodeStatus.KNIGHT_DIED): "KNIGHT_DIED",
    int(EpisodeStatus.ABORTED): "ABORTED",
}

_KNIGHT_IDX = {name: i for i, (name, _) in enumerate(KNIGHT_FEATURES)}
_BOSS_IDX = {name: i for i, (name, _) in enumerate(BOSS_FEATURES)}


# =========================================================================
# 1. Preprocessed Data Model
# =========================================================================


@dataclass
class PreprocessedStep:
    """A single decision step as produced by preprocess.py."""

    step_index: int
    episode_id: int
    is_last: bool
    outcome: int

    # Features (normalized / as stored)
    obs_knight: np.ndarray  # (14,)
    obs_boss: np.ndarray  # (9,)
    obs_fsm: np.ndarray  # (128,)
    obs_critic_extra: np.ndarray  # (2,)

    # Unscaled physical features (for 2D spatial rendering)
    unscaled_knight: np.ndarray  # (14,)
    unscaled_boss: np.ndarray  # (9,)

    # Targets & Auxiliaries
    label_pressed: np.ndarray  # (8,) bool
    label_held_frac: np.ndarray  # (8,) float
    boss_hit_any: bool
    knight_hit_any: bool
    boss_hp_delta: int
    knight_hp_delta: int

    # Derived spatial values
    @property
    def arena_width(self) -> float:
        return float(
            self.unscaled_knight[_KNIGHT_IDX["dist_left_wall"]]
            + self.unscaled_knight[_KNIGHT_IDX["dist_right_wall"]]
        )

    @property
    def knight_x(self) -> float:
        return float(self.unscaled_knight[_KNIGHT_IDX["dist_left_wall"]])

    @property
    def knight_y(self) -> float:
        return float(self.unscaled_knight[_KNIGHT_IDX["dist_floor"]])

    @property
    def boss_x(self) -> float:
        return float(self.knight_x + self.unscaled_boss[_BOSS_IDX["dx"]])

    @property
    def boss_y(self) -> float:
        return float(self.knight_y + self.unscaled_boss[_BOSS_IDX["dy"]])

    @property
    def dx(self) -> float:
        return float(self.unscaled_boss[_BOSS_IDX["dx"]])

    @property
    def dy(self) -> float:
        return float(self.unscaled_boss[_BOSS_IDX["dy"]])

    @property
    def gap_x(self) -> float:
        return float(self.unscaled_boss[_BOSS_IDX["gap_x"]])

    @property
    def gap_y(self) -> float:
        return float(self.unscaled_boss[_BOSS_IDX["gap_y"]])

    @property
    def boss_half_width(self) -> float:
        # gap_x = |dx| - (knight_bound_width + boss_bound_width)
        return float(max(0.6, abs(self.dx) - self.gap_x - 0.6))

    @property
    def boss_half_height(self) -> float:
        return float(max(0.8, abs(self.dy) - self.gap_y - 1.0))

    @property
    def knight_facing_right(self) -> bool:
        facing_boss = bool(self.unscaled_knight[_KNIGHT_IDX["knight_facing_boss"]])
        if self.dx >= 0:
            return facing_boss
        return not facing_boss

    @property
    def boss_facing_right(self) -> bool:
        facing_knight = bool(self.unscaled_boss[_BOSS_IDX["boss_facing_knight"]])
        if self.dx >= 0:
            return not facing_knight
        return facing_knight


class PreprocessedDataset:
    """Encapsulates preprocessed step arrays for one or more episodes."""

    def __init__(
        self,
        data: dict[str, np.ndarray],
        source_path: str,
        boss_id: int = 4,
        scaler: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        fsm_names: list[str] | None = None,
        decision_interval: int = 4,
    ):
        self.source_path = source_path
        self.boss_id = boss_id
        self.scaler = scaler or {}
        self.decision_interval = decision_interval
        self.fsm_names = fsm_names or fsm_state_names(boss_id)

        # Raw arrays
        self.raw_data = data
        self.n_total_steps = len(data["step"]) if "step" in data else 0

        # Partition steps into episodes
        self.episodes: dict[int, list[PreprocessedStep]] = {}
        self._build_steps()

    def _unscale(self, key: str, values: np.ndarray) -> np.ndarray:
        """Unscales standardized cont features using mean and std if available."""
        if key in self.scaler:
            mean, std = self.scaler[key]
            return (values * std + mean).astype(np.float32)
        return values.astype(np.float32)

    def _build_steps(self):
        d = self.raw_data
        if self.n_total_steps == 0:
            return

        unscaled_knight = self._unscale("obs_knight", d["obs_knight"])
        unscaled_boss = self._unscale("obs_boss", d["obs_boss"])

        ep_ids = d["episode_id"]
        unique_eps = np.unique(ep_ids)

        for ep_id in unique_eps:
            indices = np.flatnonzero(ep_ids == ep_id)
            step_list = []
            for idx in indices:
                step_obj = PreprocessedStep(
                    step_index=int(d["step"][idx]),
                    episode_id=int(ep_id),
                    is_last=bool(d["is_last"][idx]),
                    outcome=int(d["episode_outcome"][idx]),
                    obs_knight=d["obs_knight"][idx],
                    obs_boss=d["obs_boss"][idx],
                    obs_fsm=d["obs_fsm"][idx],
                    obs_critic_extra=d["obs_critic_extra"][idx],
                    unscaled_knight=unscaled_knight[idx],
                    unscaled_boss=unscaled_boss[idx],
                    label_pressed=d["label_pressed"][idx],
                    label_held_frac=d["label_held_frac"][idx],
                    boss_hit_any=bool(d["boss_hit_any"][idx]),
                    knight_hit_any=bool(d["knight_hit_any"][idx]),
                    boss_hp_delta=int(d["boss_hp_delta"][idx]),
                    knight_hp_delta=int(d["knight_hp_delta"][idx]),
                )
                step_list.append(step_obj)
            self.episodes[int(ep_id)] = step_list

    @classmethod
    def load(cls, path: str | Path, decision_interval: int = 4) -> PreprocessedDataset:
        p = Path(path)
        if p.is_dir():
            # Directory: look for train.npz or val.npz
            npz_path = p / "train.npz" if (p / "train.npz").exists() else p / "val.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"No train.npz or val.npz found in {p}")
            json_path = p / "preprocessor.json"
            return cls._load_npz_with_json(npz_path, json_path if json_path.exists() else None)

        if p.suffix.lower() == ".npz":
            json_path = p.parent / "preprocessor.json"
            return cls._load_npz_with_json(p, json_path if json_path.exists() else None)

        if p.suffix.lower() == ".bin":
            # Direct binary file: process through preprocess.py Preprocessor on the fly
            return cls._load_from_bin(p, decision_interval=decision_interval)

        raise ValueError(f"Unsupported file format: {p}")

    @classmethod
    def _load_npz_with_json(cls, npz_path: Path, json_path: Path | None) -> PreprocessedDataset:
        npz = np.load(npz_path)
        data = {k: npz[k] for k in npz.files}

        boss_id = 4
        scaler = {}
        fsm_names = None
        decision_interval = 4

        if json_path is not None and json_path.exists():
            meta = json.loads(json_path.read_text())
            boss_id = int(meta.get("boss_id", 4))
            cfg = meta.get("config", {})
            decision_interval = int(cfg.get("decision_interval", 4))
            if "scaler" in meta:
                for k, s in meta["scaler"].items():
                    scaler[k] = (
                        np.array(s["mean"], dtype=np.float64),
                        np.array(s["std"], dtype=np.float64),
                    )
            if "features" in meta and "obs_fsm" in meta["features"]:
                fsm_names = meta["features"]["obs_fsm"]

        return cls(
            data=data,
            source_path=str(npz_path),
            boss_id=boss_id,
            scaler=scaler,
            fsm_names=fsm_names,
            decision_interval=decision_interval,
        )

    @classmethod
    def _load_from_bin(cls, bin_path: Path, decision_interval: int = 4) -> PreprocessedDataset:
        """Parses through preprocess.py Preprocessor on the fly without explicit binary decoding in the UI."""
        cfg = PreprocessConfig(
            decision_interval=decision_interval,
            keep_outcomes=(
                EpisodeStatus.IN_PROGRESS,
                EpisodeStatus.BOSS_DEFEATED,
                EpisodeStatus.KNIGHT_DIED,
                EpisodeStatus.ABORTED,
            )
        )
        pre = Preprocessor(cfg)
        ep = pre.load_episode(bin_path)
        if ep is None:
            raise ValueError(f"preprocess.py could not parse episode: {bin_path}")

        steps = pre._episode_steps(ep, episode_id=0)
        return cls(
            data=steps,
            source_path=str(bin_path),
            boss_id=ep.header.boss_id,
            scaler={},
            fsm_names=fsm_state_names(ep.header.boss_id),
            decision_interval=cfg.decision_interval,
        )


# =========================================================================
# 2. 2D Preprocessed Arena Canvas Widget
# =========================================================================


class PreprocessedArenaCanvas(QWidget):
    """
    Renders the game scene in 2D space reconstructed entirely from preprocessed observation features.
    Supports zoom (mouse wheel) and pan (click-and-drag).
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(600, 450)
        self.setStyleSheet("background-color: #111318; border-radius: 8px;")

        # World camera settings (reconstructed relative arena coordinates)
        self.cam_center_x = 18.0
        self.cam_center_y = 12.0
        self.zoom = 24.0  # Pixels per arena unit

        # Drag state
        self._dragging = False
        self._last_mouse_pos = None

        # Current step to render
        self.current_step: PreprocessedStep | None = None
        self.fsm_names: list[str] = []

    def set_step(self, step: PreprocessedStep, fsm_names: list[str] | None = None):
        self.current_step = step
        if fsm_names is not None:
            self.fsm_names = fsm_names
        self.update()

    def reset_camera(self):
        if self.current_step is not None:
            w = self.current_step.arena_width
            self.cam_center_x = w / 2.0 if w > 0 else 18.0
            self.cam_center_y = 10.0
        else:
            self.cam_center_x = 18.0
            self.cam_center_y = 10.0
        self.zoom = 24.0
        self.update()

    def world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        sx = cx + (wx - self.cam_center_x) * self.zoom
        sy = cy - (wy - self.cam_center_y) * self.zoom
        return sx, sy

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        wx = self.cam_center_x + (sx - cx) / self.zoom
        wy = self.cam_center_y - (sy - cy) / self.zoom
        return wx, wy

    # --- Mouse & Interaction Events ---

    def wheelEvent(self, event: QWheelEvent):
        degrees = event.angleDelta().y() / 8.0
        steps = degrees / 15.0
        factor = 1.15**steps

        mouse_pos = event.position().toPoint()
        m_wx, m_wy = self.screen_to_world(mouse_pos.x(), mouse_pos.y())

        new_zoom = max(6.0, min(100.0, self.zoom * factor))
        self.zoom = new_zoom

        self.cam_center_x = m_wx - (mouse_pos.x() - self.width() / 2.0) / self.zoom
        self.cam_center_y = m_wy + (mouse_pos.y() - self.height() / 2.0) / self.zoom
        self.update()

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._dragging = True
            self._last_mouse_pos = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._dragging and self._last_mouse_pos is not None:
            pos = event.position().toPoint()
            delta = pos - self._last_mouse_pos
            self._last_mouse_pos = pos

            self.cam_center_x -= delta.x() / self.zoom
            self.cam_center_y += delta.y() / self.zoom
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._dragging = False
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event):
        self.reset_camera()

    # --- Painting Pipeline ---

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.TextAntialiasing, True)

            # 1. Dark Background
            painter.fillRect(self.rect(), QColor("#111318"))

            if self.current_step is None:
                painter.setPen(QColor("#64748b"))
                painter.setFont(QFont("Helvetica Neue", 14))
                painter.drawText(
                    self.rect(),
                    Qt.AlignCenter,
                    "No preprocessed step loaded.\nOpen a dataset (.npz) or recording (.bin).",
                )
                return

            step = self.current_step

            # 2. Arena Geometry (Floor, Walls, Grid)
            self._draw_arena_grid(painter, step)

            # 3. Spatial Distance / Gap Line
            self._draw_gap_vector(painter, step)

            # 4. Boss
            self._draw_boss(painter, step)

            # 5. Knight
            self._draw_knight(painter, step)

            # 6. Overhead HUD
            self._draw_hud_overlay(painter, step)
        finally:
            painter.end()

    def _draw_arena_grid(self, p: QPainter, step: PreprocessedStep):
        """Draws reconstructed floor at Y=0, left wall at X=0, right wall at X=W."""
        w = max(10.0, step.arena_width)
        floor_y = 0.0
        ceil_y = 22.0

        # Screen positions
        s_left_x, _ = self.world_to_screen(0.0, 0.0)
        s_right_x, _ = self.world_to_screen(w, 0.0)
        _, s_floor_y = self.world_to_screen(0.0, floor_y)
        _, s_ceil_y = self.world_to_screen(0.0, ceil_y)

        # Subtle vertical grid lines every 5 units
        p.setPen(QPen(QColor("#1e293b"), 1, Qt.DashLine))
        for gx in range(0, int(w) + 6, 5):
            sx, _ = self.world_to_screen(gx, 0)
            p.drawLine(int(sx), int(s_ceil_y - 20), int(sx), int(s_floor_y + 40))

        # Solid Arena Floor
        p.setPen(QPen(QColor("#38bdf8"), 2.5))
        p.drawLine(int(s_left_x - 30), int(s_floor_y), int(s_right_x + 30), int(s_floor_y))

        # Floor thickness fill below
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 23, 42, 180))
        p.drawRect(
            QRectF(
                s_left_x - 30,
                s_floor_y,
                (s_right_x - s_left_x) + 60,
                self.height() - s_floor_y + 50,
            )
        )

        # Side Walls
        p.setPen(QPen(QColor("#475569"), 2.0))
        p.drawLine(int(s_left_x), int(s_floor_y), int(s_left_x), int(s_ceil_y))
        p.drawLine(int(s_right_x), int(s_floor_y), int(s_right_x), int(s_ceil_y))

        # Ceiling Reference
        p.setPen(QPen(QColor("#334155"), 1.0, Qt.DotLine))
        p.drawLine(int(s_left_x), int(s_ceil_y), int(s_right_x), int(s_ceil_y))

        # Wall labels
        p.setFont(QFont("Monaco, Menlo, monospace", 9))
        p.setPen(QColor("#64748b"))
        p.drawText(int(s_left_x + 4), int(s_floor_y - 6), "L-Wall (X=0)")
        p.drawText(int(s_right_x - 85), int(s_floor_y - 6), f"R-Wall ({w:.1f}u)")
        p.drawText(int(s_left_x + 4), int(s_ceil_y + 14), f"Ceiling (~{ceil_y:.0f}u)")

    def _draw_gap_vector(self, p: QPainter, step: PreprocessedStep):
        """Draws dotted relative displacement vector and contact gap between Knight and Boss."""
        kx, ky = self.world_to_screen(step.knight_x, step.knight_y)
        bx, by = self.world_to_screen(step.boss_x, step.boss_y)

        p.setPen(QPen(QColor(148, 163, 184, 100), 1.0, Qt.DashLine))
        p.drawLine(int(kx), int(ky), int(bx), int(by))

        # Midpoint gap annotation
        mx = (kx + bx) / 2.0
        my = (ky + by) / 2.0
        p.setFont(QFont("Monaco, Menlo, monospace", 8))
        p.setPen(QColor("#94a3b8"))
        gap_label = f"dx:{step.dx:+.1f} dy:{step.dy:+.1f} (gap:{step.gap_x:+.1f})"
        p.drawText(int(mx - 40), int(my - 6), gap_label)

    def _draw_knight(self, p: QPainter, step: PreprocessedStep):
        """Renders the Knight capsule using dist_left_wall, dist_floor, and combat flags."""
        sx, sy = self.world_to_screen(step.knight_x, step.knight_y)
        kw = 1.2 * self.zoom
        kh = 1.8 * self.zoom

        on_ground = bool(step.unscaled_knight[_KNIGHT_IDX["on_ground"]])
        is_dashing = bool(step.unscaled_knight[_KNIGHT_IDX["is_dashing"]])
        can_dash = bool(step.unscaled_knight[_KNIGHT_IDX["can_dash"]])
        can_double_jump = bool(step.unscaled_knight[_KNIGHT_IDX["can_double_jump"]])
        is_recoiling = bool(step.unscaled_knight[_KNIGHT_IDX["is_recoiling"]])
        invuln = float(step.unscaled_knight[_KNIGHT_IDX["invuln_remaining"]])

        # 1. Dash trail blur
        if is_dashing:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(56, 189, 248, 70))
            offset = -kw if step.knight_facing_right else kw
            p.drawRoundedRect(QRectF(sx - kw / 2 + offset, sy - kh / 2, kw, kh), 6, 6)

        # 2. Invulnerability halo
        if invuln > 0:
            p.setPen(QPen(QColor("#facc15"), 1.8, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(sx, sy), kw * 0.8, kh * 0.7)

        # 3. Recoil outline
        if is_recoiling or step.knight_hit_any:
            p.setPen(QPen(QColor("#f43f5e"), 2.5))
        else:
            p.setPen(QPen(QColor("#38bdf8"), 2.0))

        # Knight Capsule Body
        p.setBrush(QColor(15, 23, 42, 230))
        p.drawRoundedRect(QRectF(sx - kw / 2, sy - kh / 2, kw, kh), 8, 8)

        # Directional Eyes
        eye_dir = 1.0 if step.knight_facing_right else -1.0
        eye_x = sx + eye_dir * (kw * 0.22)
        eye_y = sy - kh * 0.15
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(eye_x, eye_y), 3.0, 3.5)

        # Action Attack Slash effect
        if step.label_pressed[1]:  # ATTACK pressed
            p.setPen(QPen(QColor("#f8fafc"), 2.5))
            slash_x = sx + eye_dir * (kw * 0.9)
            p.drawArc(
                QRectF(slash_x - kw / 2, sy - kh / 2, kw, kh),
                int((-30 if eye_dir > 0 else 150) * 16),
                int(60 * 16),
            )

        # Kinematic Velocity Vector
        vx = float(step.unscaled_knight[_KNIGHT_IDX["knight_vx"]])
        vy = float(step.unscaled_knight[_KNIGHT_IDX["knight_vy"]])
        self._draw_velocity_vector(p, sx, sy, vx, vy, QColor("#38bdf8"))

        # Overhead status label
        p.setFont(QFont("Arial", 8))
        p.setPen(QColor("#93c5fd"))
        p.drawText(int(sx - 24), int(sy - kh / 2 - 8), "KNIGHT")

        # Ground contact indicator dot
        if on_ground:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#22c55e"))
            p.drawEllipse(QPointF(sx, sy + kh / 2 + 3), 2.5, 2.5)

    def _draw_boss(self, p: QPainter, step: PreprocessedStep):
        """Renders the Boss bounding box using dx, dy, gap, and combat features."""
        sx, sy = self.world_to_screen(step.boss_x, step.boss_y)
        bw = step.boss_half_width * 2.0 * self.zoom
        bh = step.boss_half_height * 2.0 * self.zoom

        invuln = bool(step.unscaled_boss[_BOSS_IDX["boss_invulnerable"]])
        hit = step.boss_hit_any
        facing_right = step.boss_facing_right

        # Boss Hitbox Fill & Border
        if hit:
            p.setBrush(QColor(255, 255, 255, 220))
            p.setPen(QPen(QColor("#ffffff"), 3.0))
        elif invuln:
            p.setBrush(QColor(51, 65, 85, 200))
            p.setPen(QPen(QColor("#94a3b8"), 2.5, Qt.DashLine))
        else:
            p.setBrush(QColor(185, 28, 28, 140))
            p.setPen(QPen(QColor("#ef4444"), 2.2))

        p.drawRoundedRect(QRectF(sx - bw / 2, sy - bh / 2, bw, bh), 6, 6)

        # Eye Direction
        eye_dir = 1.0 if facing_right else -1.0
        eye_x = sx + eye_dir * (bw * 0.28)
        eye_y = sy - bh * 0.15
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#fef08a") if not hit else QColor("#ef4444"))
        p.drawEllipse(QPointF(eye_x, eye_y), 4.5, 4.5)

        # Kinematic Velocity Vector
        bvx = float(step.unscaled_boss[_BOSS_IDX["boss_vx"]])
        bvy = float(step.unscaled_boss[_BOSS_IDX["boss_vy"]])
        self._draw_velocity_vector(p, sx, sy, bvx, bvy, QColor("#ef4444"))

        # Overhead Boss Health Bar
        boss_hp_frac = float(step.obs_critic_extra[1])
        hbar_w = max(40.0, bw * 0.9)
        hbar_h = 4.0
        hbar_x = sx - hbar_w / 2
        hbar_y = sy - bh / 2 - 16

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(30, 41, 59, 200))
        p.drawRoundedRect(QRectF(hbar_x, hbar_y, hbar_w, hbar_h), 2, 2)
        p.setBrush(QColor("#ef4444"))
        p.drawRoundedRect(QRectF(hbar_x, hbar_y, hbar_w * max(0.0, min(1.0, boss_hp_frac)), hbar_h), 2, 2)

        # FSM State & Timer Label
        fsm_idx = int(np.argmax(step.obs_fsm))
        state_str = (
            self.fsm_names[fsm_idx]
            if fsm_idx < len(self.fsm_names)
            else f"State {fsm_idx}"
        )
        fsm_time = float(step.unscaled_boss[_BOSS_IDX["fsm_state_time"]])
        state_label = f"Boss: {state_str} ({fsm_time:.1f}s) | HP: {boss_hp_frac * 100:.0f}%"

        p.setFont(QFont("Monaco, Menlo, monospace", 8))
        p.setPen(QColor("#fca5a5"))
        p.drawText(int(sx - 65), int(hbar_y - 5), state_label)

    def _draw_velocity_vector(
        self, p: QPainter, sx: float, sy: float, vx: float, vy: float, color: QColor
    ):
        """Draws a kinematic velocity arrow from an entity center."""
        vmag = math.hypot(vx, vy)
        if vmag < 0.2:
            return

        arrow_scale = 1.4
        ex = sx + vx * arrow_scale
        ey = sy - vy * arrow_scale

        p.setPen(QPen(color, 1.8))
        p.drawLine(int(sx), int(sy), int(ex), int(ey))

        # Arrowhead
        angle = math.atan2(-vy, vx)
        tip_size = 5.0
        t1_x = ex - tip_size * math.cos(angle - math.pi / 6)
        t1_y = ey - tip_size * math.sin(angle - math.pi / 6)
        t2_x = ex - tip_size * math.cos(angle + math.pi / 6)
        t2_y = ey - tip_size * math.sin(angle + math.pi / 6)

        p.setBrush(color)
        arrow_poly = QPolygonF([QPointF(ex, ey), QPointF(t1_x, t1_y), QPointF(t2_x, t2_y)])
        p.drawPolygon(arrow_poly)

    def _draw_hud_overlay(self, p: QPainter, step: PreprocessedStep):
        """Draws high-level info overlay on the top-left of the canvas."""
        p.setFont(QFont("Monaco, Menlo, monospace", 9))
        p.setPen(QColor("#94a3b8"))

        k_hp = float(step.obs_critic_extra[0]) * 100.0
        b_hp = float(step.obs_critic_extra[1]) * 100.0
        outcome = OUTCOME_NAMES.get(step.outcome, f"CODE_{step.outcome}")

        hud_text = (
            f"Step: {step.step_index:04d} (Ep {step.episode_id}) | "
            f"Knight HP: {k_hp:.0f}% | Boss HP: {b_hp:.0f}% | "
            f"Outcome: {outcome}"
        )
        p.drawText(15, 22, hud_text)


# =========================================================================
# 3. Timeline Controls
# =========================================================================


class PreprocessedTimelineControls(QWidget):
    """Timeline slider, synchronized decision-interval playback, and navigation controls."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(
            """
            QWidget { background-color: #161922; color: #e2e8f0; font-family: "Helvetica Neue", Arial, sans-serif; }
            QPushButton { background-color: #262c3a; border: 1px solid #3b4252; border-radius: 4px; padding: 4px 10px; color: #e2e8f0; font-weight: 500; }
            QPushButton:hover { background-color: #323a4d; border-color: #38bdf8; }
            QPushButton:pressed { background-color: #1f232e; }
            QSlider::groove:horizontal { height: 6px; background: #262c3a; border-radius: 3px; }
            QSlider::sub-page:horizontal { background: #38bdf8; border-radius: 3px; }
            QSlider::handle:horizontal { width: 14px; margin-top: -4px; margin-bottom: -4px; border-radius: 7px; background: #ffffff; }
            QComboBox { background-color: #262c3a; border: 1px solid #3b4252; border-radius: 4px; padding: 2px 6px; color: #e2e8f0; }
        """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 8)
        layout.setSpacing(6)

        # 1. Slider Row
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        layout.addWidget(self.slider)

        # 2. Controls & Counters Row
        ctrl_layout = QHBoxLayout()
        ctrl_layout.setSpacing(8)

        self.btn_first = QPushButton("|<")
        self.btn_prev10 = QPushButton("-10")
        self.btn_prev1 = QPushButton("<")
        self.btn_play = QPushButton("Play")
        self.btn_play.setStyleSheet(
            "background-color: #0284c7; color: white; font-weight: bold; min-width: 65px;"
        )
        self.btn_next1 = QPushButton(">")
        self.btn_next10 = QPushButton("+10")
        self.btn_last = QPushButton(">|")

        ctrl_layout.addWidget(self.btn_first)
        ctrl_layout.addWidget(self.btn_prev10)
        ctrl_layout.addWidget(self.btn_prev1)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_next1)
        ctrl_layout.addWidget(self.btn_next10)
        ctrl_layout.addWidget(self.btn_last)

        # Step and Time info label
        self.lbl_step_info = QLabel("Step: 0 / 0 | Time: 0.00s")
        self.lbl_step_info.setFont(QFont("Monaco, Menlo, monospace", 10))
        ctrl_layout.addWidget(self.lbl_step_info)

        ctrl_layout.addStretch()

        # Playback speed selector
        ctrl_layout.addWidget(QLabel("Speed:"))
        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.25x", "0.5x", "1.0x", "2.0x", "4.0x"])
        self.combo_speed.setCurrentText("1.0x")
        ctrl_layout.addWidget(self.combo_speed)

        # Loop checkbox
        self.chk_loop = QCheckBox("Loop")
        self.chk_loop.setChecked(True)
        ctrl_layout.addWidget(self.chk_loop)

        # Reset camera button
        self.btn_reset_cam = QPushButton("Reset Camera (R)")
        ctrl_layout.addWidget(self.btn_reset_cam)

        # Decision Interval selector (K ticks per decision step)
        ctrl_layout.addWidget(QLabel("K:"))
        self.combo_k = QComboBox()
        self.combo_k.addItems(["1", "2", "4", "8"])
        self.combo_k.setCurrentText("4")
        self.combo_k.setToolTip("Decision interval: K physics ticks per decision step (default 4)")
        ctrl_layout.addWidget(self.combo_k)

        layout.addLayout(ctrl_layout)


# =========================================================================
# 4. Preprocessed Sidebar Inspector
# =========================================================================


class PreprocessedSidebar(QScrollArea):
    """Scrollable inspector panel displaying features, targets, actor-critic values, and feature arrays."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(380)
        self.setMaximumWidth(460)
        self.setStyleSheet(
            """
            QScrollArea { border: none; background-color: #111318; }
            QWidget { background-color: #111318; color: #e2e8f0; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 11px; }
            QFrame.card { background-color: #181b24; border: 1px solid #282f3f; border-radius: 8px; margin-bottom: 6px; }
            QLabel.card-title { color: #94a3b8; font-weight: bold; font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; }
            QLabel.val { font-family: Monaco, Menlo, monospace; font-size: 11px; color: #f8fafc; }
            QLabel.pill { border-radius: 4px; padding: 2px 6px; font-weight: 600; font-size: 10px; }
        """
        )

        container = QWidget()
        self.layout = QVBoxLayout(container)
        self.layout.setContentsMargins(10, 8, 10, 10)
        self.layout.setSpacing(6)
        self.setWidget(container)

        self.current_step: PreprocessedStep | None = None
        self.fsm_names: list[str] = []
        self.decision_interval: int = 4

        self._build_cards()

    def _create_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("class", "card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        lbl = QLabel(title)
        lbl.setProperty("class", "card-title")
        layout.addWidget(lbl)
        return card, layout

    def _build_cards(self):
        # 1. Dataset & Episode Info Card
        self.card_info, info_l = self._create_card("Dataset & Episode")
        self.lbl_info_dataset = QLabel("File: -")
        self.lbl_info_boss = QLabel("Boss: -")
        self.lbl_info_outcome = QLabel("Outcome: -")
        info_l.addWidget(self.lbl_info_dataset)
        info_l.addWidget(self.lbl_info_boss)
        info_l.addWidget(self.lbl_info_outcome)
        self.layout.addWidget(self.card_info)

        # 2. Action Targets (label_pressed & label_held_frac) Card
        self.card_actions, act_l = self._create_card("Action Targets (Model Labels)")
        self.action_badges: dict[str, QLabel] = {}
        self.action_bars: dict[str, QProgressBar] = {}

        grid = QGridLayout()
        grid.setSpacing(4)
        for i, name in enumerate(ACTION_NAMES):
            badge = QLabel(name)
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet("background-color: #1e2433; color: #64748b; border-radius: 3px; padding: 2px;")
            self.action_badges[name] = badge

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            bar.setStyleSheet("QProgressBar { background: #1e2433; border-radius: 4px; } QProgressBar::chunk { background: #38bdf8; border-radius: 4px; }")
            self.action_bars[name] = bar

            grid.addWidget(badge, i // 2, (i % 2) * 2)
            grid.addWidget(bar, i // 2, (i % 2) * 2 + 1)

        act_l.addLayout(grid)
        self.layout.addWidget(self.card_actions)

        # 3. Critic & Auxiliary Features Card
        self.card_critic, crit_l = self._create_card("Critic Extra & Value Signals")
        self.bar_knight_hp = QProgressBar()
        self.bar_knight_hp.setRange(0, 100)
        self.bar_knight_hp.setStyleSheet("QProgressBar { background: #1e2433; border-radius: 4px; } QProgressBar::chunk { background: #22c55e; }")
        self.lbl_knight_hp = QLabel("Knight HP: 100%")

        self.bar_boss_hp = QProgressBar()
        self.bar_boss_hp.setRange(0, 100)
        self.bar_boss_hp.setStyleSheet("QProgressBar { background: #1e2433; border-radius: 4px; } QProgressBar::chunk { background: #ef4444; }")
        self.lbl_boss_hp = QLabel("Boss HP: 100%")

        self.lbl_hit_signals = QLabel("Hits: None | HP Deltas: K: 0, B: 0")
        self.lbl_hit_signals.setFont(QFont("Monaco, Menlo, monospace", 9))

        crit_l.addWidget(self.lbl_knight_hp)
        crit_l.addWidget(self.bar_knight_hp)
        crit_l.addWidget(self.lbl_boss_hp)
        crit_l.addWidget(self.bar_boss_hp)
        crit_l.addWidget(self.lbl_hit_signals)
        self.layout.addWidget(self.card_critic)

        # 4. Knight Features (obs_knight) Card
        self.card_knight, k_l = self._create_card("Knight State (obs_knight)")
        self.lbl_knight_pos = QLabel("Pos (L/R/Floor): -")
        self.lbl_knight_vel = QLabel("Velocity (Vx, Vy): -")
        self.lbl_knight_cds = QLabel("Cooldowns: Nail 0.0s | Invuln 0.0s")
        self.lbl_knight_flags = QLabel("Flags: -")

        for lbl in (self.lbl_knight_pos, self.lbl_knight_vel, self.lbl_knight_cds, self.lbl_knight_flags):
            lbl.setFont(QFont("Monaco, Menlo, monospace", 9))
            k_l.addWidget(lbl)
        self.layout.addWidget(self.card_knight)

        # 5. Boss Features (obs_boss & obs_fsm) Card
        self.card_boss, b_l = self._create_card("Boss State (obs_boss & obs_fsm)")
        self.lbl_boss_offsets = QLabel("Offset (dx, dy): -")
        self.lbl_boss_gaps = QLabel("Hitbox Gap (gap_x, gap_y): -")
        self.lbl_boss_vel = QLabel("Velocity (Vx, Vy): -")
        self.lbl_boss_fsm = QLabel("FSM State: -")
        self.lbl_boss_flags = QLabel("Flags: -")

        for lbl in (self.lbl_boss_offsets, self.lbl_boss_gaps, self.lbl_boss_vel, self.lbl_boss_fsm, self.lbl_boss_flags):
            lbl.setFont(QFont("Monaco, Menlo, monospace", 9))
            b_l.addWidget(lbl)
        self.layout.addWidget(self.card_boss)

        # 6. Feature Vector Values Inspector (Tree Widget)
        self.card_tree, tree_l = self._create_card("Feature Vector Inspector (Tensors)")
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Feature Name", "Unscaled / Raw", "Normalized (Z-Score)"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tree.setStyleSheet("QTreeWidget { background-color: #12151e; border: 1px solid #282f3f; border-radius: 4px; }")
        self.tree.setFixedHeight(220)
        tree_l.addWidget(self.tree)
        self.layout.addWidget(self.card_tree)

        self.layout.addStretch()

    def update_step(self, step: PreprocessedStep, dataset: PreprocessedDataset):
        self.current_step = step
        self.fsm_names = dataset.fsm_names
        self.decision_interval = dataset.decision_interval

        # 1. Dataset & Episode Info
        boss_name = BOSS_NAMES.get(dataset.boss_id, f"Boss #{dataset.boss_id}")
        outcome_str = OUTCOME_NAMES.get(step.outcome, f"Code {step.outcome}")
        self.lbl_info_dataset.setText(f"Source: {os.path.basename(dataset.source_path)}")
        self.lbl_info_boss.setText(f"Boss: {boss_name} (ID {dataset.boss_id}) | Interval K={dataset.decision_interval}")
        self.lbl_info_outcome.setText(f"Episode: {step.episode_id} | Outcome: {outcome_str} {'[LAST]' if step.is_last else ''}")

        # 2. Action Targets
        for i, name in enumerate(ACTION_NAMES):
            pressed = bool(step.label_pressed[i])
            held_frac = float(step.label_held_frac[i])
            badge = self.action_badges[name]
            bar = self.action_bars[name]

            if pressed:
                badge.setStyleSheet("background-color: #0284c7; color: #ffffff; font-weight: bold; border-radius: 3px; padding: 2px;")
            else:
                badge.setStyleSheet("background-color: #1e2433; color: #64748b; border-radius: 3px; padding: 2px;")

            bar.setValue(int(round(held_frac * 100)))

        # 3. Critic & Values
        k_hp_pct = int(round(float(step.obs_critic_extra[0]) * 100))
        b_hp_pct = int(round(float(step.obs_critic_extra[1]) * 100))
        self.lbl_knight_hp.setText(f"Knight HP: {k_hp_pct}%")
        self.bar_knight_hp.setValue(k_hp_pct)
        self.lbl_boss_hp.setText(f"Boss HP: {b_hp_pct}%")
        self.bar_boss_hp.setValue(b_hp_pct)

        k_hit = "YES" if step.knight_hit_any else "no"
        b_hit = "YES" if step.boss_hit_any else "no"
        self.lbl_hit_signals.setText(
            f"Hits: Knight={k_hit}, Boss={b_hit} | "
            f"Deltas: K={step.knight_hp_delta:+d}, B={step.boss_hp_delta:+d}"
        )

        # 4. Knight Features
        uk = step.unscaled_knight
        left_w = uk[_KNIGHT_IDX["dist_left_wall"]]
        right_w = uk[_KNIGHT_IDX["dist_right_wall"]]
        floor = uk[_KNIGHT_IDX["dist_floor"]]
        self.lbl_knight_pos.setText(f"Walls: L={left_w:.1f}u, R={right_w:.1f}u | Floor={floor:.1f}u")
        self.lbl_knight_vel.setText(f"Vel: Vx={uk[_KNIGHT_IDX['knight_vx']]:+.2f}, Vy={uk[_KNIGHT_IDX['knight_vy']]:+.2f}")

        nail_cd = uk[_KNIGHT_IDX["nail_cooldown"]]
        invuln = uk[_KNIGHT_IDX["invuln_remaining"]]
        dash_cd = uk[_KNIGHT_IDX["shadow_dash_cooldown"]]
        self.lbl_knight_cds.setText(f"CDs: Nail={nail_cd:.2f}s | Invuln={invuln:.2f}s | DashCD={dash_cd:.2f}s")

        k_flags = []
        if uk[_KNIGHT_IDX["on_ground"]]:
            k_flags.append("ON_GROUND")
        if uk[_KNIGHT_IDX["is_dashing"]]:
            k_flags.append("DASHING")
        if uk[_KNIGHT_IDX["can_dash"]]:
            k_flags.append("CAN_DASH")
        if uk[_KNIGHT_IDX["can_double_jump"]]:
            k_flags.append("DOUBLE_JUMP")
        if uk[_KNIGHT_IDX["is_recoiling"]]:
            k_flags.append("RECOIL")
        if uk[_KNIGHT_IDX["knight_facing_boss"]]:
            k_flags.append("FACING_BOSS")
        self.lbl_knight_flags.setText("Flags: " + (" ".join(k_flags) if k_flags else "None"))

        # 5. Boss Features
        ub = step.unscaled_boss
        self.lbl_boss_offsets.setText(f"Offset: dx={ub[_BOSS_IDX['dx']]:+.2f}, dy={ub[_BOSS_IDX['dy']]:+.2f}")
        self.lbl_boss_gaps.setText(f"Gap: gap_x={ub[_BOSS_IDX['gap_x']]:+.2f}, gap_y={ub[_BOSS_IDX['gap_y']]:+.2f}")
        self.lbl_boss_vel.setText(f"Vel: Vx={ub[_BOSS_IDX['boss_vx']]:+.2f}, Vy={ub[_BOSS_IDX['boss_vy']]:+.2f}")

        fsm_idx = int(np.argmax(step.obs_fsm))
        fsm_name = self.fsm_names[fsm_idx] if fsm_idx < len(self.fsm_names) else f"State_{fsm_idx}"
        fsm_time = ub[_BOSS_IDX["fsm_state_time"]]
        self.lbl_boss_fsm.setText(f"FSM: {fsm_name} ({fsm_idx}) [{fsm_time:.2f}s]")

        b_flags = []
        if ub[_BOSS_IDX["boss_invulnerable"]]:
            b_flags.append("INVULNERABLE")
        if ub[_BOSS_IDX["boss_facing_knight"]]:
            b_flags.append("FACING_KNIGHT")
        self.lbl_boss_flags.setText("Flags: " + (" ".join(b_flags) if b_flags else "None"))

        # 6. Feature Vector Table
        self._update_tree(step)

    def _update_tree(self, step: PreprocessedStep):
        self.tree.clear()

        # Knight features item
        k_item = QTreeWidgetItem(self.tree, ["obs_knight (14)", "", ""])
        k_item.setExpanded(True)
        for i, (name, _) in enumerate(KNIGHT_FEATURES):
            raw_val = f"{step.unscaled_knight[i]:.3f}"
            norm_val = f"{step.obs_knight[i]:.3f}"
            QTreeWidgetItem(k_item, [name, raw_val, norm_val])

        # Boss features item
        b_item = QTreeWidgetItem(self.tree, ["obs_boss (9)", "", ""])
        b_item.setExpanded(True)
        for i, (name, _) in enumerate(BOSS_FEATURES):
            raw_val = f"{step.unscaled_boss[i]:.3f}"
            norm_val = f"{step.obs_boss[i]:.3f}"
            QTreeWidgetItem(b_item, [name, raw_val, norm_val])

        # Critic extra item
        c_item = QTreeWidgetItem(self.tree, ["obs_critic_extra (2)", "", ""])
        for i, (name, _) in enumerate(CRITIC_EXTRA_FEATURES):
            val = f"{step.obs_critic_extra[i]:.3f}"
            QTreeWidgetItem(c_item, [name, val, val])


# =========================================================================
# 5. Main Window
# =========================================================================


class PreprocessedVisualizerWindow(QMainWindow):
    """Integrated Desktop Window combining canvas, timeline scrub bar, and sidebar."""

    def __init__(
        self,
        filepath: str | None = None,
        dataset: PreprocessedDataset | None = None,
        decision_interval: int = 4,
    ):
        super().__init__()
        self.dataset = dataset
        self.filepath = filepath
        self.decision_interval = decision_interval
        self.current_ep_id = 0
        self.current_step_idx = 0

        self.is_playing = False
        self.playback_speed = 1.0

        self.setWindowTitle("Hollow Knight Preprocessed Telemetry Visualizer")
        self.resize(1280, 800)
        self.setStyleSheet("QMainWindow { background-color: #0b0d13; }")

        # Central Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Splitter: Canvas + Controls on Left, Sidebar on Right
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # Left Container
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        self.canvas = PreprocessedArenaCanvas()
        left_layout.addWidget(self.canvas, stretch=1)

        self.controls = PreprocessedTimelineControls()
        left_layout.addWidget(self.controls, stretch=0)
        splitter.addWidget(left_widget)

        # Right Container: Sidebar
        self.sidebar = PreprocessedSidebar()
        splitter.addWidget(self.sidebar)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)

        # Menu bar
        self._setup_menu()

        # Connect signals
        self._connect_signals()

        # Set initial decision interval selector
        self.controls.combo_k.blockSignals(True)
        self.controls.combo_k.setCurrentText(str(self.decision_interval))
        self.controls.combo_k.blockSignals(False)

        # Playback timer: Hollow Knight 50Hz physics / K ticks
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        # SIGINT timer for terminal Ctrl+C handling
        self.sigint_timer = QTimer(self)
        self.sigint_timer.start(100)
        self.sigint_timer.timeout.connect(lambda: None)

        # Global event filter to intercept navigation keys regardless of focused widget
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        # Load initial file or dataset if provided
        if self.filepath and os.path.exists(self.filepath):
            self.load_file(self.filepath)
        elif self.dataset is not None:
            self.load_dataset(self.dataset)

    def _setup_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Dataset or Recording...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._on_open_file)
        file_menu.addAction(open_action)

        exit_action = QAction("&Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

    def _connect_signals(self):
        c = self.controls
        c.slider.valueChanged.connect(self.set_step_index)
        c.btn_play.clicked.connect(self.toggle_play)
        c.btn_first.clicked.connect(lambda: self.set_step_index(0))
        c.btn_last.clicked.connect(lambda: self.set_step_index(self._max_steps() - 1))
        c.btn_prev1.clicked.connect(lambda: self.step_offset(-1))
        c.btn_next1.clicked.connect(lambda: self.step_offset(1))
        c.btn_prev10.clicked.connect(lambda: self.step_offset(-10))
        c.btn_next10.clicked.connect(lambda: self.step_offset(10))
        c.combo_speed.currentTextChanged.connect(self._on_speed_changed)
        c.combo_k.currentTextChanged.connect(self._on_interval_changed)
        c.btn_reset_cam.clicked.connect(self.canvas.reset_camera)

    def _max_steps(self) -> int:
        if self.dataset is None or self.current_ep_id not in self.dataset.episodes:
            return 0
        return len(self.dataset.episodes[self.current_ep_id])

    def load_file(self, filepath: str):
        """Loads a .bin recording (preprocessed on the fly) or .npz dataset file."""
        try:
            ds = PreprocessedDataset.load(filepath, decision_interval=self.decision_interval)
            self.load_dataset(ds)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")

    def load_dataset(self, dataset: PreprocessedDataset):
        self.dataset = dataset
        if not dataset.episodes:
            return

        if dataset.decision_interval:
            self.decision_interval = dataset.decision_interval
            self.controls.combo_k.blockSignals(True)
            self.controls.combo_k.setCurrentText(str(dataset.decision_interval))
            self.controls.combo_k.blockSignals(False)

        self.current_ep_id = list(dataset.episodes.keys())[0]
        n_steps = len(dataset.episodes[self.current_ep_id])

        self.controls.slider.setRange(0, max(0, n_steps - 1))
        self.current_step_idx = 0
        self.set_step_index(0)
        self.canvas.reset_camera()

        fname = os.path.basename(dataset.source_path)
        self.setWindowTitle(f"Hollow Knight Preprocessed Visualizer - {fname}")

    def _on_interval_changed(self, text: str):
        try:
            self.decision_interval = int(text)
            if self.dataset and self.dataset.source_path.endswith(".bin"):
                # Re-preprocess on the fly with the new decision interval!
                self.load_file(self.dataset.source_path)
        except Exception as e:
            print(f"Error changing interval: {e}")

    def set_step_index(self, idx: int):
        if self.dataset is None or self.current_ep_id not in self.dataset.episodes:
            return

        steps = self.dataset.episodes[self.current_ep_id]
        if not steps:
            return

        idx = max(0, min(len(steps) - 1, idx))
        self.current_step_idx = idx

        # Update slider without triggering loop
        self.controls.slider.blockSignals(True)
        self.controls.slider.setValue(idx)
        self.controls.slider.blockSignals(False)

        step = steps[idx]
        k = self.dataset.decision_interval
        sec = (idx * k) / 50.0
        self.controls.lbl_step_info.setText(
            f"Step: {idx + 1:04d} / {len(steps):04d} | Time: {sec:.2f}s (Tick ~{idx * k})"
        )

        self.canvas.set_step(step, self.dataset.fsm_names)
        self.sidebar.update_step(step, self.dataset)

    def step_offset(self, delta: int):
        self.set_step_index(self.current_step_idx + delta)

    def toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.controls.btn_play.setText("Pause")
            self.controls.btn_play.setStyleSheet("background-color: #e11d48; color: white; font-weight: bold; min-width: 65px;")
            self._update_timer_interval()
            self.play_timer.start()
        else:
            self.controls.btn_play.setText("Play")
            self.controls.btn_play.setStyleSheet("background-color: #0284c7; color: white; font-weight: bold; min-width: 65px;")
            self.play_timer.stop()

    def _on_speed_changed(self, text: str):
        speed_map = {"0.25x": 0.25, "0.5x": 0.5, "1.0x": 1.0, "2.0x": 2.0, "4.0x": 4.0}
        self.playback_speed = speed_map.get(text, 1.0)
        if self.is_playing:
            self._update_timer_interval()

    def _update_timer_interval(self):
        # Base tick interval: (1000ms / 50Hz) * K ticks
        k = self.dataset.decision_interval if self.dataset else 4
        base_ms = (1000.0 / 50.0) * k
        interval = max(5, int(base_ms / self.playback_speed))
        self.play_timer.setInterval(interval)

    def _on_play_tick(self):
        n = self._max_steps()
        if n == 0:
            return

        nxt = self.current_step_idx + 1
        if nxt >= n:
            if self.controls.chk_loop.isChecked():
                self.set_step_index(0)
            else:
                self.toggle_play()
        else:
            self.set_step_index(nxt)

    def _on_open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Preprocessed Dataset or Recording",
            "",
            "Recordings & Datasets (*.bin *.npz);;Episode Recordings (*.bin);;Datasets (*.npz);;All Files (*)",
        )
        if path:
            self.load_file(path)

    def eventFilter(self, watched, event):
        try:
            if event.type() == QEvent.KeyPress:
                key = event.key()
                modifiers = event.modifiers()
                if key == Qt.Key_Space:
                    self.toggle_play()
                    return True
                elif key == Qt.Key_Left:
                    delta = -10 if (modifiers & Qt.ShiftModifier) else -1
                    self.step_offset(delta)
                    return True
                elif key == Qt.Key_Right:
                    delta = 10 if (modifiers & Qt.ShiftModifier) else 1
                    self.step_offset(delta)
                    return True
                elif key == Qt.Key_Home:
                    self.set_step_index(0)
                    return True
                elif key == Qt.Key_End:
                    self.set_step_index(self._max_steps() - 1)
                    return True
                elif key == Qt.Key_R:
                    self.canvas.reset_camera()
                    return True
        except KeyboardInterrupt:
            QApplication.quit()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent):
        try:
            key = event.key()
            modifiers = event.modifiers()

            if key == Qt.Key_Space:
                self.toggle_play()
                event.accept()
            elif key == Qt.Key_Left:
                delta = -10 if (modifiers & Qt.ShiftModifier) else -1
                self.step_offset(delta)
                event.accept()
            elif key == Qt.Key_Right:
                delta = 10 if (modifiers & Qt.ShiftModifier) else 1
                self.step_offset(delta)
                event.accept()
            elif key == Qt.Key_Home:
                self.set_step_index(0)
                event.accept()
            elif key == Qt.Key_End:
                self.set_step_index(self._max_steps() - 1)
                event.accept()
            elif key == Qt.Key_R:
                self.canvas.reset_camera()
                event.accept()
            else:
                super().keyPressEvent(event)
        except KeyboardInterrupt:
            QApplication.quit()


# =========================================================================
# Entry Point
# =========================================================================


def main():
    def excepthook(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            QApplication.quit()
            return
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = excepthook

    parser = argparse.ArgumentParser(
        description="Hollow Knight Preprocessed Telemetry Visualizer (Qt6)\nPreprocesses .bin recordings on the fly or loads .npz datasets."
    )
    parser.add_argument(
        "filepath",
        nargs="?",
        default=None,
        type=find(RECORDINGS_DIR, PROCESSED_DIR),
        help="Path to .bin episode recording, .npz dataset or dataset folder, or its name in data/recordings/ or data/processed/",
    )
    parser.add_argument(
        "-k",
        "--interval",
        type=int,
        default=4,
        choices=[1, 2, 4, 8],
        help="Decision interval K (physics ticks per decision step, default: 4)",
    )
    args, unknown = parser.parse_known_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Helvetica Neue", 10))

    signal.signal(signal.SIGINT, lambda sig, frame: QApplication.quit())

    sig_timer = QTimer()
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start(100)

    app.setStyleSheet("""
        QMainWindow { background-color: #0b0d13; }
        QToolTip { color: #ffffff; background-color: #1e293b; border: 1px solid #334155; }
    """)

    window = PreprocessedVisualizerWindow(filepath=args.filepath, decision_interval=args.interval)
    window.show()

    try:
        ret = app.exec()
    except KeyboardInterrupt:
        ret = 0
    sys.exit(ret)


if __name__ == "__main__":
    main()
