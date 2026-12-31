"""Install the BAGEL embedding module and AlphaGRPO prompt splits."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "Bagel/modeling/bagel/modeling_utils.py"
DATA = "alpha_grpo/dataset/alphagrpo20k"
FILES = {
    MODULE: "db32da84273ea2d302ae7add18837f1fd5f395ac23755123d8027fc0d114d8fc",
    f"{DATA}/train.jsonl": "0391f61d3fbf84259d2afb105ebb7f1c63a3550dc9218c80a672199b5ad396ec",
    f"{DATA}/test.jsonl": "1206efedf60af9cb2cb9a6a3bf3aedbe109e4d77b048ebc35df0b09f8291bcc9",
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name} (got {actual}, expected {expected})")


def install(name, expected, source):
    dest = ROOT / name
    if dest.is_file():
        verify(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        if source:
            shutil.copyfile(source / name, path)
        else:
            if name == MODULE:
                url = f"https://raw.githubusercontent.com/huangrh99/AlphaGRPO/main/{name}"
            else:
                url = f"https://media.githubusercontent.com/media/huangrh99/AlphaGRPO/main/{name}"
            with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        verify(path, expected)
        path.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alphagrpo", type=Path, help="Copy from a local AlphaGRPO checkout")
    parser.add_argument("--module-only", action="store_true", help="Skip prompt downloads")
    args = parser.parse_args()
    for name, expected in FILES.items():
        if args.module_only and name != MODULE:
            continue
        install(name, expected, args.alphagrpo)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
