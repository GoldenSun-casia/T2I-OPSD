"""Numerical and protocol checks for T2I-OPSD."""

import random
import unittest
from itertools import islice
from unittest.mock import patch

import torch

from alpha_grpo.opsd import DISTILL_STEPS, INFERENCE, ROLLOUT, endpoint_loss, sample_states
from alpha_grpo.train_opsd_beta import parse_args, train_prompts


class ObjectiveTests(unittest.TestCase):
    def test_value_and_gradient(self):
        torch.manual_seed(12)
        for dtype in [torch.float32, torch.bfloat16]:
            for beta in (0.0, 0.7, 1.0):
                with self.subTest(dtype=dtype, beta=beta):
                    xt, student, teacher, anchor = [
                        torch.randn(5, 4, dtype=dtype, requires_grad=True) for _ in range(4)
                    ]
                    t = torch.tensor(0.75, requires_grad=True)
                    loss, mse = endpoint_loss(xt, t, student, teacher, anchor, beta)
                    loss.backward()
                    with torch.no_grad():
                        velocity = beta * teacher.float() + (1.0 - beta) * anchor.float()
                        delta = t * (velocity - student.float())
                        scale = delta.abs().mean()
                        torch.testing.assert_close(loss, delta.square().sum() / scale)
                        torch.testing.assert_close(mse, delta.square().mean())
                        torch.testing.assert_close(student.grad, (-2 * t * delta / scale).to(dtype))
                    self.assertFalse(mse.requires_grad)
                    for variable in (xt, t, teacher, anchor):
                        self.assertIsNone(variable.grad)

    def test_exact_match(self):
        v = torch.ones(3, requires_grad=True)
        loss, _ = endpoint_loss(torch.zeros(3), torch.tensor(1.0), v, v, v)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        torch.testing.assert_close(v.grad, torch.zeros_like(v))

    def test_small_error(self):
        zero = torch.zeros(2)
        student = torch.tensor([1e-7, -1e-7], requires_grad=True)
        loss, _ = endpoint_loss(zero, torch.tensor(1.0), student, zero, zero)
        loss.backward()
        torch.testing.assert_close(student.grad, torch.tensor([2.0, -2.0]))

    def test_per_timestep_normalization(self):
        zero = torch.zeros(2)
        losses = [endpoint_loss(zero, torch.tensor(t), torch.ones(2), zero, zero)[0]
                  for t in (0.25, 1.0)]
        self.assertEqual(torch.stack(losses).mean().item(), 1.25)


class ProtocolTests(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.max_steps, args.lr, args.beta, args.grad_accum), (200, 1e-4, 0.7, 4))
        self.assertEqual((ROLLOUT.resolution, ROLLOUT.steps, DISTILL_STEPS), (512, 40, 24))
        self.assertEqual((INFERENCE.resolution, INFERENCE.steps), (1024, 50))
        for schedule in (ROLLOUT, INFERENCE):
            self.assertEqual((schedule.text_cfg, schedule.shift), (4.0, 3.0))
            self.assertEqual(schedule.grid_size - 1, schedule.steps)
        for ranks in (1, 2, 4, 8):
            self.assertEqual(parse_args([], ranks).grad_accum * ranks, 32)

    def test_forward_resampling(self):
        x0 = torch.ones(3, requires_grad=True)
        grid = torch.linspace(1, 0, ROLLOUT.grid_size)
        noises = [torch.full_like(x0, float(i)) for i in range(24)]
        with patch("torch.randn_like", side_effect=noises) as draw:
            states = sample_states(x0, grid, random.Random(42))
        self.assertEqual(draw.call_count, 24)
        self.assertEqual(len({t.item() for t, _ in states}), 24)
        for (t, xt), noise in zip(states, noises):
            self.assertGreater(t.item(), 0)
            self.assertFalse(xt.requires_grad)
            torch.testing.assert_close(xt, (1 - t) * x0 + t * noise)

    def test_disjoint_training_shards(self):
        prompts = list(range(19))
        shards = [list(islice(train_prompts(prompts, rank, 4, 42), 8)) for rank in range(4)]
        for start in (0, 4):
            self.assertEqual(len({p for shard in shards for p in shard[start:start + 4]}), 16)


if __name__ == "__main__":
    unittest.main()
