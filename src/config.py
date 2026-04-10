from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class DataConfig:
    data_dir: Path = Path("data")
    train_file: str = "TinyStoriesV2-GPT4-train.txt"
    valid_file: str = "TinyStoriesV2-GPT4-valid.txt"
    train_story_limit: int = 1_000_000
    valid_story_limit: int | None = None
    vocab_size: int = 4_000
    context_length: int = 256
    special_tokens: tuple[str, ...] = ("<pad>", "<unk>", "<eos>")


@dataclass(slots=True)
class ModelConfig:
    vocab_size: int
    context_length: int
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int
    dropout: float = 0.1
    positional_encoding: str = "sinusoidal"
    norm_type: str = "pre"
    tie_weights: bool = True


@dataclass(slots=True)
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_steps: int = 10_000
    warmup_steps: int = 500
    grad_clip_norm: float = 1.0
    eval_interval: int = 500
    log_interval: int = 50
    checkpoint_interval: int = 500
    num_workers: int = 0
    seed: int = 42
    use_amp: bool = True
    max_eval_batches: int | None = 100


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    output_dir: Path
    report_dir: Path

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["data"]["data_dir"] = str(self.data.data_dir)
        payload["output_dir"] = str(self.output_dir)
        payload["report_dir"] = str(self.report_dir)
        return payload


PRESET_DEFINITIONS: dict[str, dict[str, int]] = {
    "small": {
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 384,
    },
    "base": {
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 5,
        "d_ff": 768,
    },
    "large": {
        "d_model": 384,
        "n_heads": 6,
        "n_layers": 6,
        "d_ff": 1152,
    },
}


def build_experiment_config(
    preset: str,
    root_dir: Path,
    train_story_limit: int = 1_000_000,
    max_steps: int = 10_000,
) -> ExperimentConfig:
    if preset not in PRESET_DEFINITIONS:
        raise ValueError(f"Unknown preset: {preset}")

    data = DataConfig(train_story_limit=train_story_limit)
    model_kwargs = PRESET_DEFINITIONS[preset]
    model = ModelConfig(
        vocab_size=data.vocab_size,
        context_length=data.context_length,
        **model_kwargs,
    )
    training = TrainingConfig(max_steps=max_steps)
    return ExperimentConfig(
        name=preset,
        data=data,
        model=model,
        training=training,
        output_dir=root_dir / "artifacts" / preset,
        report_dir=root_dir / "reports" / preset,
    )
