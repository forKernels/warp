# cli-anything-warp

CLI harness for **NVIDIA Warp** — exposes Warp's Python API as a command-line tool
for AI agents and automation.

## Prerequisites

- Python 3.10+
- NVIDIA Warp: `pip install warp-lang` (or install from source)
- NVIDIA GPU + CUDA toolkit (optional; CPU mode available)

## Installation

```bash
cd agent-harness
pip install -e .
```

Verify:

```bash
cli-anything-warp --version
cli-anything-warp --help
```

## Usage

### One-shot commands

```bash
# Device management
cli-anything-warp device list
cli-anything-warp device info cuda:0

# Array operations
cli-anything-warp array create --shape 100,3 --dtype float32
cli-anything-warp array save --shape 10,10 --dtype float32 --fill ones -o output.npy
cli-anything-warp array info output.npy

# Mesh inspection
cli-anything-warp mesh info model.obj

# Configuration
cli-anything-warp config show
cli-anything-warp config set mode release

# Examples
cli-anything-warp example list
cli-anything-warp example list --category fem
cli-anything-warp example run example_sph
cli-anything-warp example show example_sph

# Export
cli-anything-warp export array --shape 100,3 -o data.npy
cli-anything-warp export array --shape 100,3 -o data.csv --format csv

# Session management
cli-anything-warp session new -o session.json
cli-anything-warp session load session.json
```

### JSON output (for agents)

Add `--json` to any command:

```bash
cli-anything-warp --json device list
cli-anything-warp --json config show
```

### Interactive REPL

Just run without arguments:

```bash
cli-anything-warp
```

## Running Tests

```bash
cd agent-harness
pip install -e .
python -m pytest cli_anything/warp/tests/ -v -s
```

Force installed mode:

```bash
CLI_ANYTHING_FORCE_INSTALLED=1 python -m pytest cli_anything/warp/tests/ -v -s
```
