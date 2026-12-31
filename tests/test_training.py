"""CPU checks for the shared-state queries and the paired comparison."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from alpha_grpo.train_opsd_beta import parse_args, rollout, target_velocities


class TrainingTests(unittest.TestCase):
    def test_velocity_queries_share_states_and_freeze_reference(self):
        class Adapters(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.student = torch.nn.Parameter(torch.tensor(3.0))
                self.srr = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
                self.active = "student"

            def set_adapter(self, name):
                self.active = name
                self.student.requires_grad_(name == "student")
                self.srr.requires_grad_(name == "srr")

        model = Adapters()
        inputs = []

        def velocity(xt, t, ctx, shape):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.srr.requires_grad)
            self.assertEqual(shape, (512, 512))
            inputs.append((model.active, ctx, id(xt), id(t)))
            return xt * getattr(model, model.active)

        engine = SimpleNamespace(model=model, compute_velocity_at_xt=velocity)
        states = [(torch.tensor(0.5), torch.randn(3)) for _ in range(2)]
        helpers = SimpleNamespace(prompt_context=lambda engine, prompt: prompt)
        with patch.dict(sys.modules, {"alpha_grpo.bagel_opsd": helpers}), \
                patch("torch.autocast", return_value=nullcontext()):
            teacher, reference = target_velocities(engine, "prompt", "reflection", states)
        self.assertEqual(inputs, [
            (adapter, context, id(x), id(t))
            for adapter, context in [("student", "reflection"), ("srr", "prompt")]
            for t, x in states
        ])
        for i, (_, xt) in enumerate(states):
            torch.testing.assert_close(teacher[i], xt * 3)
            torch.testing.assert_close(reference[i], xt * 2)
        self.assertEqual(model.active, "student")
        self.assertTrue(model.student.requires_grad)
        self.assertFalse(model.srr.requires_grad)

    def test_win_rate_uses_fresh_paired_noise_and_strict_comparison(self):
        args = parse_args(["--teacher-win-rate", "--monitor-reward", "imagereward"])
        for teacher_score, win in [(3, 1), (2, 0), (1, 0)]:
            with self.subTest(teacher_score=teacher_score):
                engine = Mock()
                sample = Mock(side_effect=[("first", "x0"), "student", "teacher"])
                helpers = SimpleNamespace(
                    prompt_context=Mock(return_value="prompt"),
                    reflect=Mock(return_value=("reflection", "image_context")),
                    sample_image=sample,
                )
                scores = {"first": 10, "student": 2, "teacher": teacher_score}

                def scorer(data):
                    return {"avg": [scores[data["images"][0]]]}, {}

                with patch.dict(sys.modules, {"alpha_grpo.bagel_opsd": helpers}), \
                        patch("torch.autocast", return_value=nullcontext()):
                    x0, ctx, metrics = rollout(engine, "prompt", 60, args, {"imagereward": scorer})
                self.assertEqual((x0, ctx), ("x0", "reflection"))
                helpers.reflect.assert_called_once()
                self.assertEqual([call.args[3] for call in sample.call_args_list], [60, 61, 61])
                self.assertEqual(metrics, {"monitor_reward": 10, "teacher_win_rate": win})


if __name__ == "__main__":
    unittest.main()
