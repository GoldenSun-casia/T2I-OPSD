"""Sampling schedules and the T2I-OPSD objective (Algorithm 1)."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "alpha_grpo" / "dataset" / "alphagrpo20k"
MODEL = ROOT / "checkpoints" / "BAGEL-7B-MoT"
SRR = ROOT / "checkpoints" / "AlphaGRPO-srr"
OUTPUT = ROOT / "logs" / "t2i-opsd"


@dataclass(frozen=True)
class Sampling:
    resolution: int
    steps: int
    shift: float = 3.0
    text_cfg: float = 4.0

    @property
    def shape(self):
        return (self.resolution, self.resolution)

    @property
    def grid_size(self):
        # BAGEL includes both endpoints of each integration interval.
        return self.steps + 1


ROLLOUT = Sampling(resolution=512, steps=40)
INFERENCE = Sampling(resolution=1024, steps=50)
DISTILL_STEPS = 24
BETA = 0.7
GLOBAL_BATCH = 32


@torch.no_grad()
def sample_states(x0, grid, rng, count=DISTILL_STEPS):
    """Draw distinct integration times and fresh Gaussian noise for each state."""
    indices = rng.sample(range(len(grid) - 1), count)
    return [(t, (1 - t) * x0 + t * torch.randn_like(x0)) for t in grid[indices]]


def endpoint_loss(xt, t, v_student, v_teacher, v_anchor, beta=BETA):
    """Eqs. (11)–(13) for one image at one time."""
    xt, t = xt.detach().float(), t.detach().float()
    with torch.no_grad():
        anchor = v_anchor.float()
        v_target = anchor + beta * (v_teacher.float() - anchor)
        x_target = xt - t * v_target
    x_student = xt - t * v_student.float()
    error = x_student - x_target
    scale = error.detach().abs().mean()
    scale = torch.where(scale == 0, 1.0, scale)
    squared = error.square()
    return squared.sum() / scale, squared.detach().mean()


def read_prompts(path, limit=None):
    prompts = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            prompt = json.loads(line).get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Missing prompt in {path} at line {index}")
            prompts.append(prompt)
            if len(prompts) == limit:
                break
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts
