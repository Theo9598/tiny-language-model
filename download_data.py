from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


FILES = {
    "TinyStoriesV2-GPT4-train.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt?download=true",
    "TinyStoriesV2-GPT4-valid.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt?download=true",
}


def sha256_for_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"Skipping existing file: {target}")
        return

    print(f"Downloading {target.name} ...")
    with urllib.request.urlopen(url) as response, target.open("wb") as handle:
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                percent = 100.0 * downloaded / total
                print(
                    f"\r{target.name}: {downloaded / (1 << 20):.1f} MB / {total / (1 << 20):.1f} MB ({percent:.1f}%)",
                    end="",
                    flush=True,
                )
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download TinyStories text files.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    for filename, url in FILES.items():
        target = args.data_dir / filename
        download(url, target)
        print(f"{filename} sha256: {sha256_for_file(target)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
