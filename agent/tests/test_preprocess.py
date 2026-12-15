"""Unit tests for preprocessing, mirroring symmetry, and offline/live parity."""

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from dataset.preprocess import PreprocessConfig, Preprocessor, _mirror
from game.boss_states import MIRROR_STATE_PAIRS, fsm_state_names
from game.protocol import ActionButtons, EpisodeStatus, write_episode
from policy.model import FLAT_INPUTS, POLICY_INPUTS
from tests.test_protocol import make_entity, make_frame, make_header


def _write_synthetic_episode(
    path: Path,
    *,
    boss_id: int = 4,
    n_frames: int = 17,
    outcome: EpisodeStatus = EpisodeStatus.BOSS_DEFEATED,
    fsm_state_id: int = 1,
    with_gap: bool = False,
) -> tuple:
    header = make_header(boss_id=boss_id)
    frames = []
    for i in range(n_frames):
        fid = i + 2 if (with_gap and i >= 6) else i
        is_last = i == n_frames - 1
        held = ActionButtons.RIGHT | ActionButtons.ATTACK if i % 2 == 1 else ActionButtons.LEFT
        pressed = ActionButtons.ATTACK if i % 4 == 1 else ActionButtons.NONE
        ents = [make_entity(1, x=24.0 - 0.2 * i, y=28.0)] if i % 2 == 0 else []
        frames.append(
            make_frame(
                fid,
                boss_id=boss_id,
                boss_hp=max(0, 260 - 10 * i),
                knight_hp=9 if i < 10 else 8,
                is_done=outcome if is_last else EpisodeStatus.IN_PROGRESS,
                held=held,
                pressed=pressed,
                entities=ents,
                fsm_state_id=fsm_state_id,
            )
        )
    write_episode(path, header, frames)
    return header, frames


class TestPreprocess(unittest.TestCase):
    def test_mirror_is_involution_for_all_configured_bosses(self):
        with tempfile.TemporaryDirectory() as tmp:
            for boss_id, pairs in MIRROR_STATE_PAIRS.items():
                names = fsm_state_names(boss_id)
                left_id = names.index(pairs[0][0]) if pairs else 1
                path = Path(tmp) / f"boss_{boss_id}.bin"
                _write_synthetic_episode(path, boss_id=boss_id, fsm_state_id=left_id)

                pre = Preprocessor(PreprocessConfig(decision_interval=4, mirror_augment=False))
                ep = pre.load_episode(path)
                self.assertIsNotNone(ep)
                steps = pre._episode_steps(ep, episode_id=0)

                mirrored = _mirror(steps, boss_id)
                restored = _mirror(mirrored, boss_id)

                for key in ("obs_knight", "obs_boss", "obs_entities", "obs_fsm", "label_pressed", "label_held_frac"):
                    np.testing.assert_allclose(restored[key], steps[key], atol=1e-6)

                if pairs:
                    right_id = names.index(pairs[0][1])
                    self.assertTrue((mirrored["obs_fsm"][:, right_id] == 1.0).all())

    def test_build_dataset_split_and_live_transform_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths = []
            episodes_raw = []
            for i in range(5):
                p = tmp_dir / f"ep_{i}.bin"
                episodes_raw.append(_write_synthetic_episode(p, boss_id=4, n_frames=17 + 4 * i, fsm_state_id=1))
                paths.append(p)

            pre = Preprocessor(PreprocessConfig(decision_interval=4, val_fraction=0.2, mirror_augment=True, seed=0))
            train, val = pre.build_dataset(paths)

            # Fight-level split: no episode_id overlap between train and val
            self.assertEqual(len(set(train["episode_id"].tolist()) & set(val["episode_id"].tolist())), 0)
            # Critic-only features must never be in policy inputs
            self.assertNotIn("obs_critic_extra", FLAT_INPUTS)
            self.assertNotIn("obs_critic_extra", POLICY_INPUTS)

            # Save/load scaler and verify transform_frame matches build_dataset on a validation episode
            json_path = tmp_dir / "preprocessor.json"
            pre.save(json_path)
            loaded = Preprocessor.load(json_path)

            val_ep_id = int(val["episode_id"][0])
            header, frames = episodes_raw[val_ep_id]
            loaded.start_episode(header, frames[0].header)

            live_obs = loaded.transform_frame(frames[0])
            val_idx = int(np.flatnonzero((val["episode_id"] == val_ep_id) & (val["step"] == 0))[0])

            for key in ("obs_knight", "obs_boss", "obs_fsm", "obs_entities", "entity_mask", "obs_critic_extra"):
                np.testing.assert_allclose(live_obs[key], val[key][val_idx], atol=1e-5)

    def test_drops_gapped_and_aborted_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            good = tmp_dir / "good.bin"
            gapped = tmp_dir / "gapped.bin"
            aborted = tmp_dir / "aborted.bin"

            _write_synthetic_episode(good, boss_id=4)
            _write_synthetic_episode(gapped, boss_id=4, with_gap=True)
            _write_synthetic_episode(aborted, boss_id=4, outcome=EpisodeStatus.IN_PROGRESS)

            pre = Preprocessor(PreprocessConfig(val_fraction=0.0, mirror_augment=False))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertIsNone(pre.load_episode(gapped))
            self.assertTrue(any("frame_id gap" in str(w.message) for w in caught))

            aborted_ep = pre.load_episode(aborted)
            self.assertEqual(aborted_ep.outcome, EpisodeStatus.ABORTED)

            train, _ = pre.build_dataset([good, gapped, aborted])
            self.assertEqual(set(train["episode_id"].tolist()), {0})


if __name__ == "__main__":
    unittest.main()
