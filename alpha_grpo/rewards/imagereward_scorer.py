# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Modified for T2I-OPSD with portable checkpoint paths.

import os

import torch

# ImageReward imports these helpers from transformers.modeling_utils.
import transformers.modeling_utils as _mu
import transformers.pytorch_utils as _pu

for _name in (
    "apply_chunking_to_forward",
    "find_pruneable_heads_and_indices",
    "prune_linear_layer",
):
    if not hasattr(_mu, _name) and hasattr(_pu, _name):
        setattr(_mu, _name, getattr(_pu, _name))

import ImageReward as RM


class ImageRewardScorer(torch.nn.Module):
    def __init__(self, device="cuda", dtype=torch.float32):
        super().__init__()
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                            "checkpoints", "ImageReward")
        self.model_path = os.environ.get("IMAGEREWARD_MODEL_PATH", os.path.join(root, "ImageReward.pt"))
        med_config = os.environ.get("IMAGEREWARD_MED_CONFIG", os.path.join(root, "med_config.json"))
        self.device = device
        self.dtype = dtype
        self.model = RM.load(self.model_path, device=device, med_config=med_config).eval().to(dtype=dtype)
        self.model.requires_grad_(False)

    @torch.no_grad()
    def forward(self, prompts, images):
        return [self.model.score(prompt, image) for prompt, image in zip(prompts, images)]
