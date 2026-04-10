from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer
from torch.utils.data import Dataset

from src.config import DataConfig
from src.utils import ensure_dir, write_json


TEXT_CHUNK_SIZE = 1 << 20


def build_cache_tag(config: DataConfig) -> str:
    valid_limit = "all" if config.valid_story_limit is None else str(config.valid_story_limit)
    return (
        f"vs{config.vocab_size}_ctx{config.context_length}"
        f"_train{config.train_story_limit}_valid{valid_limit}"
    )


def detect_separator(sample: str) -> str | None:
    candidates = ["<|endoftext|>", "\n\n\n", "\n\n"]
    for candidate in candidates:
        if candidate in sample:
            return candidate
    return None


def iter_stories(path: Path, limit: int | None = None) -> Iterator[str]:
    buffer = ""
    emitted = 0
    separator: str | None = None

    with path.open("r", encoding="utf-8") as handle:
        while True:
            chunk = handle.read(TEXT_CHUNK_SIZE)
            if not chunk:
                break
            buffer += chunk
            if separator is None and len(buffer) >= 4096:
                separator = detect_separator(buffer)

            if separator is None:
                continue

            parts = buffer.split(separator)
            buffer = parts.pop()
            for part in parts:
                story = part.strip()
                if not story:
                    continue
                yield story
                emitted += 1
                if limit is not None and emitted >= limit:
                    return

    tail = buffer.strip()
    if tail and (limit is None or emitted < limit):
        yield tail


def sample_stories(path: Path, limit: int = 3) -> list[str]:
    return list(iter_stories(path, limit=limit))


def build_tokenizer(tokenizer_path: Path, train_path: Path, config: DataConfig) -> Tokenizer:
    ensure_dir(tokenizer_path.parent)
    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.decoder = ByteLevelDecoder()
        tokenizer.save(str(tokenizer_path))
        return tokenizer

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=config.vocab_size,
        special_tokens=list(config.special_tokens),
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(
        iter_stories(train_path, limit=config.train_story_limit),
        trainer=trainer,
    )
    tokenizer.post_processor = TemplateProcessing(single="$A", pair="$A $B")
    tokenizer.save(str(tokenizer_path))
    return tokenizer


def _token_cache_paths(cache_dir: Path, split: str) -> tuple[Path, Path]:
    return cache_dir / f"{split}.bin", cache_dir / f"{split}.json"


def encode_split_to_cache(
    tokenizer: Tokenizer,
    text_path: Path,
    cache_dir: Path,
    split: str,
    story_limit: int | None,
) -> dict:
    ensure_dir(cache_dir)
    bin_path, meta_path = _token_cache_paths(cache_dir, split)
    if meta_path.exists() and bin_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <eos> token.")

    total_tokens = 0
    total_stories = 0
    with bin_path.open("wb") as handle:
        for story in iter_stories(text_path, limit=story_limit):
            encoding = tokenizer.encode(story)
            token_ids = encoding.ids + [eos_id]
            np.asarray(token_ids, dtype=np.uint16).tofile(handle)
            total_tokens += len(token_ids)
            total_stories += 1

    metadata = {
        "split": split,
        "bin_path": str(bin_path),
        "total_tokens": total_tokens,
        "total_stories": total_stories,
    }
    write_json(meta_path, metadata)
    return metadata


class TokenChunkDataset(Dataset):
    def __init__(self, bin_path: Path, context_length: int) -> None:
        self.bin_path = bin_path
        self.context_length = context_length
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        usable = max(len(self.tokens) - 1, 0)
        self.num_samples = usable // context_length

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.context_length
        stop = start + self.context_length
        x = np.asarray(self.tokens[start:stop], dtype=np.int64)
        y = np.asarray(self.tokens[start + 1 : stop + 1], dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def prepare_datasets(
    tokenizer: Tokenizer,
    config: DataConfig,
    root_dir: Path,
) -> dict:
    data_dir = root_dir / config.data_dir
    cache_dir = root_dir / "artifacts" / "cache" / build_cache_tag(config)
    tokenizer_path = cache_dir / "tokenizer.json"

    train_path = data_dir / config.train_file
    valid_path = data_dir / config.valid_file
    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError(
            "TinyStories data files were not found. Run download_data.py first."
        )

    tokenizer.save(str(tokenizer_path))
    train_meta = encode_split_to_cache(
        tokenizer=tokenizer,
        text_path=train_path,
        cache_dir=cache_dir,
        split="train",
        story_limit=config.train_story_limit,
    )
    valid_meta = encode_split_to_cache(
        tokenizer=tokenizer,
        text_path=valid_path,
        cache_dir=cache_dir,
        split="valid",
        story_limit=config.valid_story_limit,
    )

    train_dataset = TokenChunkDataset(Path(train_meta["bin_path"]), config.context_length)
    valid_dataset = TokenChunkDataset(Path(valid_meta["bin_path"]), config.context_length)

    dataset_summary = {
        "train_tokens": train_meta["total_tokens"],
        "valid_tokens": valid_meta["total_tokens"],
        "train_stories": train_meta["total_stories"],
        "valid_stories": valid_meta["total_stories"],
        "train_samples": len(train_dataset),
        "valid_samples": len(valid_dataset),
        "tokenizer_path": str(tokenizer_path),
    }
    write_json(cache_dir / "dataset_summary.json", dataset_summary)
    return {
        "train_dataset": train_dataset,
        "valid_dataset": valid_dataset,
        "summary": dataset_summary,
        "tokenizer_path": tokenizer_path,
    }
