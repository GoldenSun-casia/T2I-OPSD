"""Generate images from a trained T2I-OPSD student."""

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_grpo.opsd import MODEL, OUTPUT, read_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--student", type=Path, default=OUTPUT / "student_final")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--jsonl", type=Path)
    parser.add_argument("--output", type=Path, help="PNG file for a single prompt or folder for JSONL")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from alpha_grpo.bagel_opsd import generate, load_bagel

    if args.jsonl:
        prompts = read_prompts(args.jsonl)
        folder = args.output or Path("outputs")
        folder.mkdir(parents=True, exist_ok=True)
    else:
        prompts = [args.prompt]
        path = args.output or Path("outputs/sample.png")
        path.parent.mkdir(parents=True, exist_ok=True)

    engine = load_bagel(args.model_path, args.student, torch.device("cuda", 0))
    for index, prompt in enumerate(prompts):
        if args.jsonl:
            path = folder / f"{index:04d}.png"
        image = generate(engine, prompt, args.seed + index)
        image.save(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
