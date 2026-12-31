# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Modified for T2I-OPSD with portable checkpoint paths.

import os
from typing import Sequence

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints")
DEFAULT_PROCESSOR_PATH = os.path.join(_CKPT, "CLIP-ViT-H-14-laion2B-s32B-b79K")
DEFAULT_MODEL_PATH = os.path.join(_CKPT, "PickScore_v1")


class PickScoreScorer(torch.nn.Module):
    """Persistent PickScore scorer for aligned image/prompt pairs."""

    def __init__(self, device="cuda", dtype=torch.float32):
        super().__init__()
        processor_path = os.environ.get(
            "PICKSCORE_PROCESSOR_PATH", DEFAULT_PROCESSOR_PATH
        )
        model_path = os.environ.get("PICKSCORE_MODEL_PATH", DEFAULT_MODEL_PATH)

        self.device = torch.device(device)
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(processor_path)
        self.model = AutoModel.from_pretrained(model_path).eval().to(self.device)
        self.model = self.model.to(dtype=dtype)
        self.model.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self, prompts: Sequence[str], images: Sequence[Image.Image]
    ) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        images = [image.convert("RGB") for image in images]
        if len(prompts) != len(images):
            raise ValueError(
                "PickScore requires one prompt per image: "
                f"got {len(prompts)} prompts and {len(images)} images"
            )
        if not images:
            return torch.empty(0, device=self.device, dtype=torch.float32)

        image_inputs = self.processor(images=images, return_tensors="pt")
        text_inputs = self.processor(
            text=prompts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        image_inputs = {
            key: value.to(device=self.device)
            for key, value in image_inputs.items()
        }
        text_inputs = {
            key: value.to(device=self.device)
            for key, value in text_inputs.items()
        }

        image_embs = self.model.get_image_features(**image_inputs)
        text_embs = self.model.get_text_features(**text_inputs)
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)

        scores = self.model.logit_scale.exp() * (text_embs * image_embs).sum(dim=-1)
        return scores.float().contiguous()
