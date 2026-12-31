# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Sequence

import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import Compose, InterpolationMode, Normalize, ToTensor
import torchvision.transforms.functional as functional

from hpsv2.src.open_clip import create_model, get_tokenizer


DEFAULT_BACKBONE_PATH = ""
DEFAULT_CHECKPOINT_PATH = ""
HPS_CHECKPOINT_FILES = {
    "v2.0": "HPS_v2_compressed.pt",
    "v2.1": "HPS_v2.1_compressed.pt",
}
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)


class ResizeMaxSize(nn.Module):
    def __init__(self, max_size: int, fill: int = 0):
        super().__init__()
        self.max_size = max_size
        self.fill = fill

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        scale = self.max_size / float(max(height, width))
        if scale != 1.0:
            new_size = tuple(round(dim * scale) for dim in (height, width))
            image = functional.resize(
                image, new_size, interpolation=InterpolationMode.BICUBIC
            )
            pad_h = self.max_size - new_size[0]
            pad_w = self.max_size - new_size[1]
            image = functional.pad(
                image,
                [
                    pad_w // 2,
                    pad_h // 2,
                    pad_w - pad_w // 2,
                    pad_h - pad_h // 2,
                ],
                fill=self.fill,
            )
        return image


def _download_hf_file(repo_id: str, filename: str, env_name: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(
            f"Set {env_name} to a local file or install huggingface_hub."
        ) from error
    return hf_hub_download(repo_id=repo_id, filename=filename)


def _resolve_hps_backbone() -> str:
    explicit_path = os.environ.get("HPSV2_BACKBONE_PATH", DEFAULT_BACKBONE_PATH)
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(
                f"HPSV2_BACKBONE_PATH does not exist: {explicit_path}"
            )
        return explicit_path
    return _download_hf_file(
        repo_id="laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        filename="open_clip_pytorch_model.bin",
        env_name="HPSV2_BACKBONE_PATH",
    )


def _resolve_hps_checkpoint(version: str) -> str:
    explicit_path = os.environ.get("HPSV2_CHECKPOINT_PATH")
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(
                f"HPSV2_CHECKPOINT_PATH does not exist: {explicit_path}"
            )
        return explicit_path
    if version == "v2.1" and os.path.isfile(DEFAULT_CHECKPOINT_PATH):
        return DEFAULT_CHECKPOINT_PATH
    return _download_hf_file(
        repo_id="xswu/HPSv2",
        filename=HPS_CHECKPOINT_FILES[version],
        env_name="HPSV2_CHECKPOINT_PATH",
    )


class HPSv2Scorer(nn.Module):
    """HPSv2 scorer that loads model and checkpoint only once per DDP rank."""

    def __init__(self, device="cuda", dtype=torch.float32, version="v2.1"):
        super().__init__()
        if version not in HPS_CHECKPOINT_FILES:
            raise ValueError(
                f"unsupported HPS version {version!r}; choose from "
                f"{tuple(HPS_CHECKPOINT_FILES)}"
            )
        backbone_path = _resolve_hps_backbone()
        checkpoint_path = _resolve_hps_checkpoint(version)

        self.device = torch.device(device)
        self.dtype = dtype
        self.model = create_model(
            "ViT-H-14",
            backbone_path,
            precision="amp",
            device=self.device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            output_dict=True,
        )
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        del checkpoint
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.tokenizer = get_tokenizer("ViT-H-14")

        image_mean = getattr(self.model.visual, "image_mean", None)
        image_std = getattr(self.model.visual, "image_std", None)
        image_size = self.model.visual.image_size
        if isinstance(image_size, tuple):
            image_size = image_size[0]
        self.preprocess = Compose(
            [
                ToTensor(),
                ResizeMaxSize(image_size),
                Normalize(
                    mean=image_mean or OPENAI_DATASET_MEAN,
                    std=image_std or OPENAI_DATASET_STD,
                ),
            ]
        )

    @torch.no_grad()
    def forward(
        self, prompts: Sequence[str], images: Sequence[Image.Image]
    ) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        images = list(images)
        if len(prompts) != len(images):
            raise ValueError(
                "HPSv2 requires one prompt per image: "
                f"got {len(prompts)} prompts and {len(images)} images"
            )
        if not images:
            return torch.empty(0, device=self.device, dtype=torch.float32)

        pixels = torch.stack(
            [self.preprocess(image.convert("RGB")) for image in images]
        ).to(device=self.device, dtype=self.dtype, non_blocking=True)
        text = self.tokenizer(prompts).to(device=self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.device.type == "cuda",
        ):
            outputs = self.model(pixels, text)
        image_features = outputs["image_features"]
        text_features = outputs["text_features"]
        return (image_features * text_features).sum(dim=-1).float().contiguous()
