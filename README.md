# Lossless Haar Stem for Small-Object Detection

Chandan Sheikder

Source code for the small-object detection study. This repository contains code and configuration only. Logs, results, figures, PDFs, checkpoints, and other generated artifacts are not included.

## Repository layout

| Path | Contents |
|---|---|
| `ofsw/` | Training, evaluation, model modules, and experiment scripts |
| `edge/deploy/` | ONNX export and TensorRT benchmark scripts |
| `datasets/` | Dataset configuration files |
| `scripts/` | Dataset checks and diagnostic scripts |
| Root Python files | Small helpers for reports and result collection |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

Install the dependencies needed for your environment. This repository does not currently include a root `requirements.txt`.

## Training and evaluation

The main training entry point is `ofsw/train.py`:

```bash
python3 ofsw/train.py --help
```

Two additional training helpers are available:

```bash
python3 train_yolo12.py --help
python3 train_yolo11.py --help
```

Evaluation helpers:

```bash
python3 -m ofsw.evaluator --help
python3 scripts/evaluator_check.py
```

## Deployment

The deployment scripts export models to ONNX, build TensorRT engines, and measure latency:

```bash
cd edge/deploy
python3 scripts/export_onnx.py
bash scripts/20_build_trt.sh
bash scripts/30_bench.sh
```

TensorRT engines are tied to the GPU, TensorRT version, and driver used to build them. Build each engine on the machine that will run it.

## Tests

```bash
python3 -m pytest ofsw/tests -q
python3 ofsw/test_budget_rules.py
```

## Author

Chandan Sheikder
