# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Adapted for T2I-OPSD.
"""Train the prompt-only BAGEL student with on-policy self-distillation."""

import argparse
import json
import os
import random
import sys
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_grpo.opsd import (
    BETA, DATA, DISTILL_STEPS, GLOBAL_BATCH, INFERENCE, MODEL, OUTPUT, ROLLOUT, SRR,
    endpoint_loss, read_prompts, sample_states,
)


def parse_args(argv=None, world_size=8):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--srr-lora", type=Path, default=SRR)
    parser.add_argument("--train-jsonl", type=Path, default=DATA / "train.jsonl")
    parser.add_argument("--test-jsonl", type=Path, default=DATA / "test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--grad-accum", type=int, help="Defaults to 32 / world_size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50, help="Set to 0 to skip evaluation")
    parser.add_argument("--eval-num", type=int, default=8)
    scores = ("", "imagereward", "pickscore", "hpsv2")
    parser.add_argument("--monitor-reward", choices=scores, default="")
    parser.add_argument("--eval-reward", choices=scores, default="")
    parser.add_argument("--teacher-win-rate", action="store_true", help="ImageReward pairs (Appendix E.2)")
    parser.add_argument("--wandb-project", default="")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    if args.grad_accum is None:
        if GLOBAL_BATCH % world_size:
            parser.error("Set --grad-accum when world size does not divide 32")
        args.grad_accum = GLOBAL_BATCH // world_size
    if args.grad_accum < 1 or args.max_steps < 1 or not args.lr > 0:
        parser.error("Gradient accumulation, update count and learning rate must be positive")
    if not 0 <= args.beta <= 1:
        parser.error("Expected 0 <= beta <= 1")
    if min(args.eval_every, args.save_every) < 0 or (args.eval_every and args.eval_num < 1):
        parser.error("Expected nonnegative intervals and a positive evaluation size")
    return args


def train_prompts(prompts, rank, world_size, seed):
    if len(prompts) < world_size:
        raise ValueError("Expected at least one training prompt per rank")
    rng = random.Random(seed)
    order = list(range(len(prompts)))
    while True:
        rng.shuffle(order)
        for index in order[rank:len(order) - len(order) % world_size:world_size]:
            yield prompts[index]


def make_scorers(args, device):
    from alpha_grpo.rewards.rewards import multi_score

    names = {args.monitor_reward}
    if args.eval_every:
        names.add(args.eval_reward)
    if args.teacher_win_rate:
        names.add("imagereward")
    return {name: multi_score(device, {name: 1.0}) for name in sorted(names) if name}


@torch.no_grad()
def score(scorer, prompt, image):
    values, _ = scorer(dict(images=[image], prompts=[prompt], metadata=[{}]))
    return float(values["avg"][0])


@torch.no_grad()
def rollout(engine, prompt, seed, args, scorers):
    from alpha_grpo.bagel_opsd import prompt_context, reflect, sample_image

    engine.model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        student = prompt_context(engine, prompt)
        image, x0 = sample_image(engine, student, ROLLOUT, seed, return_endpoint=True)
        teacher, cfg = reflect(engine, prompt, image, keep_image_context=args.teacher_win_rate)
        if args.teacher_win_rate:
            pair_seed = seed + 1
            plain = sample_image(engine, student, ROLLOUT, pair_seed)
            corrected = sample_image(engine, teacher, ROLLOUT, pair_seed, cfg_context=cfg)
    metrics = {}
    if args.monitor_reward:
        metrics["monitor_reward"] = score(scorers[args.monitor_reward], prompt, image)
    if args.teacher_win_rate:
        reward = scorers["imagereward"]
        metrics["teacher_win_rate"] = float(score(reward, prompt, corrected) > score(reward, prompt, plain))
    return x0, teacher, metrics


@torch.no_grad()
def target_velocities(engine, prompt, teacher, states):
    """Query both targets on exactly the same re-noised latents as the student."""
    from alpha_grpo.bagel_opsd import prompt_context

    def velocities(ctx):
        return [engine.compute_velocity_at_xt(xt, t, ctx, ROLLOUT.shape) for t, xt in states]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        v_teacher = velocities(teacher)
        engine.model.set_adapter("srr")
        engine.model.requires_grad_(False)
        try:
            v_anchor = velocities(prompt_context(engine, prompt))
        finally:
            engine.model.set_adapter("student")
    return v_teacher, v_anchor


def train_image(engine, student, prompt, grid, rng, seed, args, scorers, sync):
    x0, teacher, metrics = rollout(engine, prompt, seed, args, scorers)
    states = sample_states(x0, grid, rng)
    v_teacher, v_anchor = target_velocities(engine, prompt, teacher, states)
    del teacher
    student.train()
    losses = torch.zeros(2, device=x0.device)
    for i, (t, xt) in enumerate(states):
        last = sync and i == len(states) - 1
        with nullcontext() if last else student.no_sync():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_student = student(prompt, xt, t)
            loss, mse = endpoint_loss(xt, t, v_student, v_teacher[i], v_anchor[i], args.beta)
            (loss / (len(states) * args.grad_accum)).backward()
        losses += torch.stack((loss.detach(), mse))
    metrics["loss"], metrics["target_mse"] = (losses / len(states)).tolist()
    return metrics


@torch.no_grad()
def evaluate(engine, prompts, step, args, scorers, device):
    from alpha_grpo.bagel_opsd import generate

    folder = args.output_dir / "eval" / f"step_{step:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    engine.model.eval()
    total = 0.0
    for idx in range(dist.get_rank(), len(prompts), dist.get_world_size()):
        prompt = prompts[idx]
        image = generate(engine, prompt, args.seed + 10_000_000 + idx)
        image.save(folder / f"{idx:04d}.png")
        if args.eval_reward:
            total += score(scorers[args.eval_reward], prompt, image)
    total = torch.tensor(total, dtype=torch.float64, device=device)
    dist.all_reduce(total)
    return {"eval_reward": total.item() / len(prompts)} if args.eval_reward else {}


def train(args, device):
    from alpha_grpo.bagel_opsd import StudentVelocity, load_bagel

    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    rng = random.Random(args.seed + rank)
    prompts = train_prompts(read_prompts(args.train_jsonl), rank, world, args.seed)
    evaluation = read_prompts(args.test_jsonl, args.eval_num) if args.eval_every else []
    batch = world * args.grad_accum
    config = dict(vars(args), world_size=world, global_batch=batch, distill_steps=DISTILL_STEPS,
                  rollout=asdict(ROLLOUT), inference=asdict(INFERENCE))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    run = None
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if (args.output_dir / "metrics.jsonl").exists():
            raise FileExistsError(f"Choose a new --output-dir for this run ({args.output_dir})")
        (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if args.wandb_project and not args.no_wandb:
            import wandb
            run = wandb.init(project=args.wandb_project, dir=str(args.output_dir), config=config)
        print(f"Training {args.max_steps} updates, global batch {batch}, "
              f"{DISTILL_STEPS} of {ROLLOUT.steps} steps per image", flush=True)

    engine = load_bagel(args.model_path, args.srr_lora, device, training=True)
    student = DDP(StudentVelocity(engine), device_ids=[device.index],
                  broadcast_buffers=False, gradient_as_bucket_view=True)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    grid = engine.get_timesteps(ROLLOUT.grid_size, ROLLOUT.shift, device)
    scorers = make_scorers(args, device)

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        for micro in range(args.grad_accum):
            index = (step - 1) * batch + micro * world + rank
            values = train_image(engine, student, next(prompts), grid, rng,
                                 args.seed + 2 * index, args, scorers, micro + 1 == args.grad_accum)
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()

        sums = torch.tensor(list(totals.values()), dtype=torch.float64, device=device)
        dist.all_reduce(sums)
        metrics = dict(zip(totals, (sums / batch).tolist()))
        metrics.update(step=step, grad_norm=norm.item(), lr=args.lr)
        if args.eval_every and step % args.eval_every == 0:
            metrics.update(evaluate(engine, evaluation, step, args, scorers, device))

        if rank == 0:
            line = json.dumps(metrics, allow_nan=False)
            with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                print(line, file=stream)
            print(line, flush=True)
            if run:
                run.log(metrics, step=step)
            if step == args.max_steps or (args.save_every and step % args.save_every == 0):
                name = "student_final" if step == args.max_steps else f"student_step{step}"
                engine.model.save_pretrained(str(args.output_dir / name), selected_adapters=["student"],
                                             save_embedding_layers=False)
    if run:
        run.finish()
    dist.barrier()


def main():
    args = parse_args(world_size=int(os.environ.get("WORLD_SIZE", 1)))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if "RANK" not in os.environ:
        os.environ.update(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29502")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=1))
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
