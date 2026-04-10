from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from src.train_utils import load_checkpoint


def normalize_rows(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / matrix.norm(dim=1, keepdim=True).clamp(min=1e-8)


def nearest_neighbors(embedding: torch.Tensor, token_id: int, k: int) -> list[int]:
    normalized = normalize_rows(embedding)
    query = normalized[token_id]
    scores = normalized @ query
    scores[token_id] = -1.0
    return torch.topk(scores, k=k).indices.tolist()


def nearest_for_vector(embedding: torch.Tensor, vector: torch.Tensor, k: int, exclude: set[int]) -> list[int]:
    normalized = normalize_rows(embedding)
    query = vector / vector.norm().clamp(min=1e-8)
    scores = normalized @ query
    for index in exclude:
        scores[index] = -1.0
    return torch.topk(scores, k=k).indices.tolist()


def token_id_or_raise(tokenizer, token: str) -> int:
    candidates = [token]
    if not token.startswith("Ġ"):
        candidates.append(f"Ġ{token}")
    for candidate in candidates:
        token_id = tokenizer.token_to_id(candidate)
        if token_id is not None:
            return token_id

    encoded = tokenizer.encode(token).ids
    if len(encoded) == 1:
        return encoded[0]
    pieces = [tokenizer.id_to_token(idx) for idx in encoded]
    raise ValueError(f"Token not found as a single vocabulary item: {token}. Pieces: {pieces}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Inspect learned token embeddings.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--single-token", type=str, default="dad")
    parser.add_argument("--analogy-a", type=str, default="bird")
    parser.add_argument("--analogy-b", type=str, default="fly")
    parser.add_argument("--analogy-c", type=str, default="swim")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    model, tokenizer, checkpoint = load_checkpoint(args.checkpoint)
    embedding = model.token_embedding.weight.detach().cpu()

    single_id = token_id_or_raise(tokenizer, args.single_token)
    single_neighbors = nearest_neighbors(embedding, single_id, args.top_k)

    a_id = token_id_or_raise(tokenizer, args.analogy_a)
    b_id = token_id_or_raise(tokenizer, args.analogy_b)
    c_id = token_id_or_raise(tokenizer, args.analogy_c)
    analogy_vector = embedding[a_id] - embedding[b_id] + embedding[c_id]
    analogy_neighbors = nearest_for_vector(
        embedding,
        analogy_vector,
        args.top_k,
        exclude={a_id, b_id, c_id},
    )

    report = {
        "single_token": {
            "token": args.single_token,
            "neighbors": [tokenizer.id_to_token(idx) for idx in single_neighbors],
        },
        "analogy": {
            "expression": f"{args.analogy_a} - {args.analogy_b} + {args.analogy_c}",
            "neighbors": [tokenizer.id_to_token(idx) for idx in analogy_neighbors],
        },
        "checkpoint_step": checkpoint["step"],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
