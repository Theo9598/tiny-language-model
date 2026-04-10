from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

from src.config import ExperimentConfig, ModelConfig
from src.data import build_cache_tag, build_tokenizer, prepare_datasets, sample_stories
from src.model import TinyTransformerLM
from src.utils import append_jsonl, count_parameters, ensure_dir, safe_perplexity, set_seed, write_json


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def create_dataloaders(datasets: dict, config: ExperimentConfig) -> tuple[DataLoader, DataLoader]:
    train_dataset = datasets["train_dataset"]
    valid_dataset = datasets["valid_dataset"]
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty after token chunking.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_dataset) >= config.training.batch_size,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, valid_loader


def learning_rate_for_step(step: int, config: ExperimentConfig) -> float:
    warmup = config.training.warmup_steps
    max_steps = config.training.max_steps
    base_lr = config.training.learning_rate
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * cosine


@torch.no_grad()
def evaluate(
    model: TinyTransformerLM,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int | None,
) -> dict:
    model.eval()
    losses: list[float] = []
    tokens = 0
    for batch_index, (x, y) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
        tokens += x.numel()
    mean_loss = sum(losses) / max(1, len(losses))
    return {
        "loss": mean_loss,
        "perplexity": safe_perplexity(mean_loss),
        "tokens": tokens,
        "batches": len(losses),
    }


def save_checkpoint(
    path: Path,
    model: TinyTransformerLM,
    optimizer: AdamW,
    scaler: GradScaler,
    config: ExperimentConfig,
    step: int,
    best_val_loss: float,
    dataset_summary: dict,
    tokenizer_path: Path,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
            "experiment": config.to_dict(),
            "dataset_summary": dataset_summary,
            "tokenizer_path": str(tokenizer_path),
        },
        path,
    )


def plot_training_curves(log_path: Path, output_path: Path) -> None:
    if not log_path.exists():
        return
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        return

    start_index = 0
    last_step = -1
    for index, entry in enumerate(entries):
        step = entry.get("step", -1)
        if step < last_step:
            start_index = index
        last_step = step

    train_steps: list[int] = []
    train_losses: list[float] = []
    val_steps: list[int] = []
    val_losses: list[float] = []

    for entry in entries[start_index:]:
        if entry["type"] == "train":
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        elif entry["type"] == "eval":
            val_steps.append(entry["step"])
            val_losses.append(entry["loss"])

    if not train_steps:
        return

    plt.figure(figsize=(10, 6))
    if len(train_steps) == 1:
        plt.scatter(train_steps, train_losses, label="train loss", s=60)
    else:
        plt.plot(train_steps, train_losses, label="train loss", marker="o", markersize=3)
    if val_steps:
        if len(val_steps) == 1:
            plt.scatter(val_steps, val_losses, label="validation loss", s=60)
        else:
            plt.plot(val_steps, val_losses, label="validation loss", marker="o", markersize=3)

    all_steps = train_steps + val_steps
    if len(set(all_steps)) == 1:
        step = all_steps[0]
        plt.xlim(step - 0.5, step + 0.5)

    plt.xlabel("Gradient step")
    plt.ylabel("Cross-entropy loss")
    plt.title("TinyStories training curve")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def run_training(config: ExperimentConfig, root_dir: Path) -> dict:
    set_seed(config.training.seed)
    ensure_dir(config.output_dir)
    ensure_dir(config.output_dir / "checkpoints")
    ensure_dir(config.report_dir)

    train_path = root_dir / config.data.data_dir / config.data.train_file
    cache_dir = root_dir / "artifacts" / "cache" / build_cache_tag(config.data)
    tokenizer_path = cache_dir / "tokenizer.json"
    tokenizer = build_tokenizer(tokenizer_path, train_path, config.data)
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != config.model.vocab_size:
        config.model.vocab_size = actual_vocab_size
    datasets = prepare_datasets(tokenizer, config.data, root_dir)

    samples = sample_stories(train_path, limit=3)
    example_text = ""
    if samples:
        example_text = samples[0].split(".")[0].strip()
        if example_text:
            example_text += "."
        else:
            example_text = samples[0][:120]
    example_encoding = tokenizer.encode(example_text) if example_text else None
    write_json(
        config.report_dir / "data_preview.json",
        {
            "samples": samples,
            "dataset_summary": datasets["summary"],
        },
    )
    write_json(
        config.report_dir / "tokenizer_example.json",
        {
            "text": example_text,
            "tokens": example_encoding.tokens if example_encoding is not None else [],
            "ids": example_encoding.ids if example_encoding is not None else [],
            "vocab_size": config.data.vocab_size,
        },
    )
    write_json(
        config.report_dir / "architecture_summary.json",
        {
            "description": (
                "Input token IDs are mapped to token embeddings, combined with sinusoidal positional "
                "encodings, passed through a stack of pre-norm transformer blocks with causal "
                "self-attention and feed-forward layers, normalized, and projected to vocabulary logits."
            ),
            "model_config": config.to_dict()["model"],
        },
    )

    device = get_device()
    model = TinyTransformerLM(config.model).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    amp_enabled = config.training.use_amp and device.type == "cuda"
    scaler = GradScaler(device=device.type, enabled=amp_enabled)

    train_loader, valid_loader = create_dataloaders(datasets, config)
    train_iterator = iter(train_loader)
    metrics_log = config.output_dir / "metrics.jsonl"
    summary_path = config.output_dir / "summary.json"

    train_losses: list[float] = []
    best_val_loss = float("inf")
    tokens_processed = 0
    start_time = time.perf_counter()

    initial_loss_reference = math.log(config.model.vocab_size)

    for step in range(config.training.max_steps):
        try:
            x, y = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            x, y = next(train_iterator)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        lr = learning_rate_for_step(step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.item())
        train_losses.append(loss_value)
        tokens_processed += x.numel()

        if step % config.training.log_interval == 0 or step == config.training.max_steps - 1:
            append_jsonl(
                metrics_log,
                {
                    "type": "train",
                    "step": step,
                    "loss": loss_value,
                    "perplexity": safe_perplexity(loss_value),
                    "learning_rate": lr,
                    "tokens_processed": tokens_processed,
                },
            )

        if step % config.training.eval_interval == 0 or step == config.training.max_steps - 1:
            eval_metrics = evaluate(
                model,
                valid_loader,
                device=device,
                amp_enabled=amp_enabled,
                max_batches=config.training.max_eval_batches,
            )
            append_jsonl(
                metrics_log,
                {
                    "type": "eval",
                    "step": step,
                    **eval_metrics,
                },
            )

            if eval_metrics["loss"] < best_val_loss:
                best_val_loss = eval_metrics["loss"]
                save_checkpoint(
                    config.output_dir / "checkpoints" / "best.pt",
                    model,
                    optimizer,
                    scaler,
                    config,
                    step,
                    best_val_loss,
                    datasets["summary"],
                    datasets["tokenizer_path"],
                )

        if step % config.training.checkpoint_interval == 0 or step == config.training.max_steps - 1:
            save_checkpoint(
                config.output_dir / "checkpoints" / "latest.pt",
                model,
                optimizer,
                scaler,
                config,
                step,
                best_val_loss,
                datasets["summary"],
                datasets["tokenizer_path"],
            )

    total_time = time.perf_counter() - start_time
    plot_training_curves(metrics_log, config.report_dir / "training_curve.png")

    summary = {
        "preset": config.name,
        "device": str(device),
        "parameter_count": count_parameters(model),
        "initial_loss_reference_ln_vocab": initial_loss_reference,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "best_validation_loss": best_val_loss,
        "best_validation_perplexity": safe_perplexity(best_val_loss),
        "tokens_processed": tokens_processed,
        "tokens_per_second": tokens_processed / max(total_time, 1e-6),
        "total_training_time_seconds": total_time,
        "dataset_summary": datasets["summary"],
        "norm_type": config.model.norm_type,
        "positional_encoding": config.model.positional_encoding,
        "weight_tying": config.model.tie_weights,
    }
    write_json(summary_path, summary)
    return summary


def load_checkpoint(checkpoint_path: Path) -> tuple[TinyTransformerLM, Tokenizer, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = TinyTransformerLM(ModelConfig(**checkpoint["experiment"]["model"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(Path(checkpoint["tokenizer_path"])))
    tokenizer.decoder = ByteLevelDecoder()
    return model, tokenizer, checkpoint
