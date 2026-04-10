# TinyStories Transformer Homework

## Start here

- Writeup: [`reports/hw3_tinystories_writeup.tex`](reports/hw3_tinystories_writeup.tex)
- Main training curve: [`reports/base/training_curve.png`](reports/base/training_curve.png)
- Base-model summary: [`artifacts/base/summary.json`](artifacts/base/summary.json)
- Generation samples: [`reports/base/generated_samples.txt`](reports/base/generated_samples.txt)
- Experiment comparison: [`reports/experiment_model_size_samples.txt`](reports/experiment_model_size_samples.txt)

This project implements a full TinyStories language-model pipeline:

- dataset download
- BPE tokenizer training
- token caching and chunked causal-LM datasets
- decoder-only transformer training
- text generation with temperature and top-k/top-p sampling
- embedding-space analysis

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130
python download_data.py
python train.py --preset base
python generate.py --checkpoint artifacts\base\checkpoints\best.pt --prompt "Once upon a time,"
python analyze_embeddings.py --checkpoint artifacts\base\checkpoints\best.pt
```

If you do not have an NVIDIA GPU, skip the CUDA-specific `torch` reinstall command.

## Repository contents

This repository keeps the source code and homework writeup artifacts needed to reproduce the assignment workflow.

- `src/`, `train.py`, `generate.py`, `analyze_embeddings.py`: code
- `reports/`: LaTeX writeup, plots, sample outputs, and experiment summaries
- `artifacts/*/summary.json` and `artifacts/*/metrics.jsonl`: lightweight training summaries

The raw TinyStories data files and large checkpoint/cache files are not stored in git because they are too large for a normal GitHub repository. Use `download_data.py` to fetch the dataset locally.

## Presets

- `small`
- `base`
- `large`

Each preset shares the same training pipeline and differs only in model size.
