"""Unit tests for Policy DeepSets invariants, action decoding, and checkpointing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from game.protocol import ActionButtons
from policy.actions import (
    PRESS_TICKS,
    PULSED,
    actions_to_held,
    kl_divergence,
    sample_actions,
    tick_masks,
    to_action_held,
)
from policy.checkpoint import load_policy, save_policy
from policy.model import Policy


class TestPolicy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.policy = Policy(input_dim=32, entity_dim=17, hidden=[64, 64], entity_hidden=[32, 32]).eval()

    def test_deepsets_permutation_invariance(self):
        x = torch.randn(4, 32)
        entities = torch.randn(4, 8, 17)
        mask = torch.tensor(
            [
                [True, True, True, False, False, False, False, False],
                [True, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False],
                [True, True, True, True, True, False, False, False],
            ]
        )

        perm = torch.tensor([2, 0, 4, 1, 7, 3, 6, 5])
        with torch.no_grad():
            out_a = self.policy(x, entities, mask)
            out_b = self.policy(x, entities[:, perm], mask[:, perm])

        for key in out_a:
            torch.testing.assert_close(out_a[key], out_b[key], atol=1e-5, rtol=1e-5)

    def test_entity_masking_ignores_padded_slots(self):
        x = torch.randn(3, 32)
        entities = torch.randn(3, 6, 17)
        mask = torch.tensor(
            [
                [True, True, False, False, False, False],
                [False, False, False, False, False, False],
                [True, False, False, False, False, False],
            ]
        )

        entities_noisy = entities.clone()
        entities_noisy[~mask] = 999.0

        with torch.no_grad():
            out_clean = self.policy(x, entities, mask)
            out_noisy = self.policy(x, entities_noisy, mask)

        for key in out_clean:
            self.assertTrue(torch.isfinite(out_clean[key]).all())
            torch.testing.assert_close(out_clean[key], out_noisy[key], atol=1e-5, rtol=1e-5)

    def test_checkpoint_round_trip(self):
        x = torch.randn(2, 32)
        entities = torch.randn(2, 4, 17)
        mask = torch.ones(2, 4, dtype=torch.bool)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pre_json = tmp_dir / "preprocessor.json"
            pre_json.write_text(json.dumps({"dummy": True}))

            model_dir = tmp_dir / "model"
            save_policy(model_dir, self.policy, pre_json)
            loaded = load_policy(model_dir)

            with torch.no_grad():
                out_orig = self.policy(x, entities, mask)
                out_loaded = loaded(x, entities, mask)

            for key in out_orig:
                torch.testing.assert_close(out_orig[key], out_loaded[key])

    def test_actions_mutually_exclusive_and_tick_masks(self):
        x = torch.randn(16, 32)
        entities = torch.randn(16, 4, 17)
        mask = torch.ones(16, 4, dtype=torch.bool)

        with torch.no_grad():
            outputs = self.policy(x, entities, mask)

        greedy = to_action_held(outputs)
        gen = torch.Generator().manual_seed(42)
        sampled = actions_to_held(sample_actions(outputs, gen))

        for masks in (greedy, sampled):
            for m in masks:
                btn = ActionButtons(int(m))
                self.assertFalse((ActionButtons.LEFT in btn) and (ActionButtons.RIGHT in btn))
                self.assertFalse((ActionButtons.UP in btn) and (ActionButtons.DOWN in btn))

        # Pulsed buttons only held for the first PRESS_TICKS ticks; movement and jump stay held
        held = int(ActionButtons.RIGHT | ActionButtons.JUMP | ActionButtons.ATTACK | ActionButtons.DASH)
        per_tick = tick_masks(held, k=4)
        self.assertEqual(len(per_tick), 4)
        for t, m in enumerate(per_tick):
            self.assertTrue(m & int(ActionButtons.RIGHT))
            self.assertTrue(m & int(ActionButtons.JUMP))
            if t < PRESS_TICKS:
                self.assertEqual(m & int(PULSED), int(ActionButtons.ATTACK | ActionButtons.DASH))
            else:
                self.assertEqual(m & int(PULSED), 0)

    def test_kl_divergence_properties(self):
        x = torch.randn(8, 32)
        entities = torch.randn(8, 4, 17)
        mask = torch.ones(8, 4, dtype=torch.bool)
        other = Policy(input_dim=32, entity_dim=17, hidden=[64, 64], entity_hidden=[32, 32]).eval()

        with torch.no_grad():
            p = self.policy(x, entities, mask)
            q = other(x, entities, mask)

        kl_same = kl_divergence(p, p)
        kl_diff = kl_divergence(p, q)
        torch.testing.assert_close(kl_same, torch.zeros_like(kl_same), atol=1e-5, rtol=0)
        self.assertTrue((kl_diff > 0).all())


if __name__ == "__main__":
    unittest.main()
