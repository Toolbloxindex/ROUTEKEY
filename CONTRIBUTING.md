# Contributing to DRIFTGEIST

Thank you for your interest in contributing to DRIFTGEIST.

## Development Setup

```bash
git clone https://github.com/Toolbloxindex/driftgeist.git
cd driftgeist
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[neural,dev]"
```

Optional: build the native Rust OSM PBF compiler (for country and state shards):

```bash
cd rust/driftgeist-compile
cargo build --release
cd ../..
```

Optional: install distortion-aware radial lens calibration (`AnyCalib`):

```bash
pip install -e ".[calibration]"
```

## Running Tests

All unit tests run on pure CPU with zero network calls required:

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
python -m py_compile driftgeist/*.py run.py
node --check driftgeist/web/app.js
```

## Guidelines

1. Keep the core runtime pure Python, PyTorch, OpenCV, ONNX, and optional standalone Rust CLI so macOS Apple Silicon (MPS), Linux CUDA, and CPU-only hosts all work cleanly.
2. Never use GPS metadata, EXIF coordinates, or dashcam HUD watermarks (speed, coordinates, timestamps) for localization.
3. Preserve strict prefix-invariant causality in `live` inference mode.
4. Report honest benchmark results including Oracle-unsolvable controls, wrong-country abstention (`p_null`), and zero-peek blind evaluations.
