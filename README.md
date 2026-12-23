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

```shell
uv run --no-sync pyrefly check
```
