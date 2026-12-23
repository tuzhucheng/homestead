# Homestead
A monorepo of flexible, reusable shared components for reproducing AI research on accessible hardware

## Setup

Install [uv](https://docs.astral.sh/uv/) and run the command for your machine.

```shell
# Linux with an NVIDIA GPU.
uv sync --extra cuda

# Linux CPU or macOS. Apple Silicon supports GPU acceleration via MPS.
uv sync --extra cpu
```

## Type and tensor shape checks

We use Pyrefly for tensor shape checking. See a getting started guide [here](https://pyrefly.org/en/docs/tensor-shapes-setup), a tutorial [here](https://pyrefly.org/en/docs/tensor-shapes-tutorial-basics), and a YouTube talk at SF Python [here](https://youtu.be/1aziWccIun0?si=GC9HFFAejfomBPZJ&t=323). See code examples [here](https://github.com/stroxler/shape-types-oct-2026/blob/21e79db56fb5159c3bcaeddfedd485e481fce5c0/small_examples/simple_torch_models.py).

```shell
uv run --no-sync pyrefly check
```
