# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Adapted for T2I-OPSD training and single-round generation.
"""BAGEL model loading, sampling and conditioning for T2I-OPSD."""

import os
import sys
from copy import deepcopy
from pathlib import Path

import torch
from accelerate import init_empty_weights
from peft import PeftModel
from safetensors.torch import load_file

from .opsd import INFERENCE, ROOT, ROLLOUT

sys.path.insert(0, str(ROOT / "Bagel"))
from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae
from inferencer import InterleaveInferencer, GEN_THINK_SYSTEM_PROMPT


REFLECTION_PROMPT = """The user requires to generate image of `{}`. You tried to generate an image based on the user's request, but you failed to create the correct image.
Reflect on what went wrong and write down the editing instruction that will help you do better and refine the image to meet user's request based on your own reflection."""


def load_bagel(model_path, adapter_path, device, *, training=False):
    adapter_path = Path(adapter_path)
    if (adapter_path / "student" / "adapter_config.json").is_file():
        adapter_path = adapter_path / "student"

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 378, 14)

    config = BagelConfig(
        visual_gen=True, visual_und=True,
        llm_config=llm_config, vit_config=vit_config, vae_config=vae_config,
        vit_max_num_patch_per_side=70, connector_act='gelu_pytorch_tanh',
        latent_patch_size=2, max_latent_size=64,
    )
    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    state = load_file(os.path.join(model_path, "ema.safetensors"), device="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.language_model.resize_token_embeddings(len(tokenizer))
    model.set_progress_bar_config(disable=True)
    model.head_dtype = torch.bfloat16
    model.to(device, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(
        model, str(adapter_path), adapter_name="student", is_trainable=training,
    )
    if training:
        config = model.peft_config["student"]
        if (config.r, config.lora_alpha) != (32, 64):
            raise ValueError("Expected the AlphaGRPO-SRR adapter with rank 32 and alpha 64")
        model.load_adapter(str(adapter_path), adapter_name="srr", is_trainable=False)
        model.set_adapter("student")
    else:
        model.requires_grad_(False)
    inferencer = InterleaveInferencer(
        model.eval(), vae_model.to(device, dtype=torch.float32).eval(),
        tokenizer, vae_transform, vit_transform, new_token_ids,
    )
    inferencer.use_flex_attention = False
    return inferencer


def prompt_context(engine, prompt):
    return engine.update_context_text([prompt], engine.init_gen_context())


@torch.no_grad()
def reflect(engine, prompt, image, *, keep_image_context=False):
    ctx = prompt_context(engine, GEN_THINK_SYSTEM_PROMPT)
    image = engine.vae_transform.resize_transform(pil_img2rgb(image))
    ctx = engine.update_context_image([image], ctx)
    image_ctx = deepcopy(ctx) if keep_image_context else None
    ctx = engine.update_context_text([REFLECTION_PROMPT.format(prompt)], ctx)
    reflection = engine.gen_text(ctx, max_length=2048, do_sample=False)
    return engine.update_context_text(reflection, ctx), image_ctx


@torch.no_grad()
def sample_image(engine, ctx, schedule, seed, *, cfg_context=None, return_endpoint=False):
    if cfg_context is None:
        cfg_context = engine.init_gen_context()
    result = engine.gen_image(
        [schedule.shape], ctx,
        cfg_text_precontext=cfg_context, cfg_img_precontext=cfg_context,
        cfg_text_scale=schedule.text_cfg, cfg_img_scale=1.0,
        num_timesteps=schedule.grid_size, timestep_shift=schedule.shift,
        deterministic=True, batch_forward_cfg=True,
        generators=[torch.Generator().manual_seed(seed)],
        return_log_probs=return_endpoint,
    )
    if return_endpoint:
        images, trajectory, _ = result
        return images[0], trajectory[-1]
    return result[0]


@torch.no_grad()
def generate(engine, prompt, seed):
    """Prompt-only inference with the trained student."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return sample_image(engine, prompt_context(engine, prompt), INFERENCE, seed)


class StudentVelocity(torch.nn.Module):
    """Include the trainable prompt encoder and velocity query in one DDP forward."""

    def __init__(self, engine):
        super().__init__()
        self.model = engine.model
        self.engine = engine

    def forward(self, prompt, xt, t):
        ctx = prompt_context(self.engine, prompt)
        return self.engine.compute_velocity_at_xt(xt, t, ctx, ROLLOUT.shape)
