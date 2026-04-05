# WARP.md — cli-anything SOP for NVIDIA Warp

## Software Overview

**NVIDIA Warp** is a Python framework for high-performance simulation and spatial computing.
It JIT-compiles Python kernel functions to efficient CPU/CUDA code for physics simulation,
geometry processing, robotics, and ML integration.

- **Version**: 1.13.0.dev0
- **License**: Apache 2.0
- **Backend**: Warp Python library (`import warp as wp`)
- **Native code**: C++/CUDA in `warp/native/`, built via `build_lib.py`

## Backend Engine

Warp IS the backend — it is a Python library, not a GUI application. The CLI wraps the
library's Python API directly via `import warp as wp`.

Key backend capabilities:
- JIT compilation of `@wp.kernel` functions to CPU (LLVM/Clang) or GPU (NVRTC/CUDA)
- Multi-device execution (CPU + multiple CUDA GPUs)
- Automatic differentiation via `wp.Tape`
- Spatial data structures: `Mesh`, `HashGrid`, `Volume` (NanoVDB), `BVH`
- Array operations with NumPy/PyTorch/JAX interop
- Kernel cache management

## GUI-to-CLI Mapping

Since Warp is a library (not a GUI), the CLI exposes its programmatic API:

| Warp API | CLI Command |
|----------|-------------|
| `wp.get_devices()` | `device list` |
| `wp.get_device(name)` | `device info <name>` |
| `wp.set_device(name)` | `device set-default <name>` |
| `wp.zeros()`, `wp.ones()` | `array create` |
| `wp.Mesh()` | `mesh load <file>` |
| `wp.config.*` | `config show`, `config set` |
| `wp.examples.*` | `example list`, `example run` |
| `wp.load_module()` | `module load <file>` |
| `wp.build.*` | `build lib`, `build docs` |

## Data Model

- **Arrays**: `wp.array` — multi-dimensional typed arrays on CPU/GPU
- **Meshes**: `wp.Mesh` — triangle meshes with BVH acceleration
- **Volumes**: `wp.Volume` — NanoVDB sparse volumes
- **Kernels**: `wp.Kernel` — JIT-compiled parallel functions
- **Modules**: `wp.Module` — collections of kernels/functions from a Python file
- **Config**: `warp.config` — global settings (mode, cache, verbosity)

## Existing CLI Tools

Warp has no dedicated CLI. It provides:
- `python -m warp.tests` — test runner
- `python -m warp.examples.browse` — example browser (opens directory)
- `python -m warp.examples.<subdir>.<name>` — run specific examples

## CLI Architecture

### Command Groups

1. **device** — Device discovery and management
2. **array** — Array creation, inspection, I/O
3. **mesh** — Mesh loading and inspection
4. **config** — Configuration management
5. **example** — Example listing and execution
6. **module** — Module inspection
7. **build** — Build native libraries and docs
8. **session** — Session state management

### State Model

- Session state stored in JSON files
- Tracks: default device, loaded modules, created arrays, config overrides
- Serialized via `session save`/`session load`

### Output Format

- Human-readable tables/status for interactive use
- `--json` flag on every command for machine-readable output
- JSON output follows: `{"status": "ok"|"error", "data": {...}, "message": "..."}`

## Required Dependencies

- Python 3.10+
- `warp-lang` (the Warp package itself)
- NVIDIA GPU + CUDA toolkit (for GPU operations; CPU-only mode available)
- `click` (CLI framework)
- `prompt_toolkit` (REPL, optional)
