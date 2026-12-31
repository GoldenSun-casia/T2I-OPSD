# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Adapted for package-relative scorer imports in T2I-OPSD.

from PIL import Image
import torch

def _tensor_to_pil_images(images):
    """Convert NCHW float tensor to list of PIL Images."""
    images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu()
    images = images.permute(0, 2, 3, 1).numpy()
    return [Image.fromarray(img) for img in images]


def pickscore_score(device):
    from .pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = _tensor_to_pil_images(images)
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def imagereward_score(device):
    from .imagereward_scorer import ImageRewardScorer

    scorer = ImageRewardScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = _tensor_to_pil_images(images)
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def hpsv2_score(device):
    from .hpsv2_scorer import HPSv2Scorer

    scorer = HPSv2Scorer(dtype=torch.float32, device=device, version="v2.1")

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = _tensor_to_pil_images(images)
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def multi_score(device, score_dict):
    score_functions = {"imagereward": imagereward_score, "pickscore": pickscore_score, "hpsv2": hpsv2_score}
    score_fns={}
    for score_name, weight in score_dict.items():
        score_fns[score_name] = score_functions[score_name](device) if 'device' in score_functions[score_name].__code__.co_varnames else score_functions[score_name]()

    def _fn(input_data, only_strict=True):
        total_scores = []
        score_metas = {}
        score_details = {}

        for score_name, weight in score_dict.items():
            scores, rewards = score_fns[score_name](**input_data)
            score_details[score_name] = scores
            weighted_scores = [weight * score for score in scores]

            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]

            if len(rewards) and isinstance(rewards, list):
                for reward in rewards:
                    for k, v in reward.items():
                        if k not in score_metas:
                            score_metas[k] = []
                        score_metas[k].append(v)
        score_details['avg'] = total_scores
        return score_details, score_metas

    return _fn
