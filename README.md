# T2I-OPSD

**Learning from Reflection: On-Policy Self-Distillation for Text-to-Image Generation**

**Accepted at ICLR 2027** · [Model weights](https://huggingface.co/sjy090520/T2I-OPSD) · [Training loop](alpha_grpo/train_opsd_beta.py) · [Distillation loss](alpha_grpo/opsd.py)

**T2I-OPSD learns from self-reflection during training and generates images in one round from a prompt alone.**

For each prompt, the model generates an image and describes what to fix. The same model then acts as both teacher and student on identical noisy latents. The teacher uses the image and reflection to guide its predictions. The student learns from those predictions with only the prompt as context.

## Setup

Use Python 3.12 and a CUDA GPU with BF16 support.

```bash
git clone https://github.com/GoldenSun-casia/T2I-OPSD.git
cd T2I-OPSD
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
python scripts/prepare.py --module-only
```

Download the weights you need and place them in the following directories.

| Model | Used for | Local path |
| --- | --- | --- |
| [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) | Inference and training | `checkpoints/BAGEL-7B-MoT` |
| [T2I-OPSD](https://huggingface.co/sjy090520/T2I-OPSD) | Inference | `checkpoints/T2I-OPSD` |
| [AlphaGRPO-SRR](https://huggingface.co/huangrh9/AlphaGRPO-srr) | Training | `checkpoints/AlphaGRPO-srr` |

## Inference

```bash
python -m alpha_grpo.generate --student checkpoints/T2I-OPSD \
    --prompt "Two blue cups to the left of a red teapot on a wooden table." \
    --output outputs/teapot.png
```

## Training

```bash
python scripts/prepare.py
bash scripts/run_train_t2i_opsd.sh
```

The default run uses 8 GPUs and saves the trained adapter to `logs/t2i-opsd/student_final/student/`.

[License](LICENSE) · [Third-party notices](THIRD_PARTY.md)
