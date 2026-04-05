---
name: "cli-anything-warp"
description: "CLI harness for NVIDIA Warp — 18 command groups covering devices, kernels, modules, arrays, meshes, volumes, sparse matrices, config, examples, export, interop, benchmarks, builds, simulation, FEM, autodiff, rendering, and spatial data structures"
---

# cli-anything-warp

Command-line interface for NVIDIA Warp, exposing its full Python API for AI agents and automation.

## Installation

```bash
pip install warp-lang   # Required: the Warp library
pip install -e .        # From the agent-harness directory
```

## Command Syntax

```
cli-anything-warp [--json] [--version] COMMAND [ARGS...]
```

Global flags:
- `--json` — JSON output for all commands: `{"status": "ok"|"error", "data": {...}, "message": "..."}`
- `--version` — Show version

## Command Groups (18)

### device — Device management
```bash
cli-anything-warp device list
cli-anything-warp device info <name>           # cpu, cuda:0
cli-anything-warp device set-default <name>
```

### kernel — Kernel inspection & cache
```bash
cli-anything-warp kernel list                  # List loaded kernels
cli-anything-warp kernel info <name>           # Kernel signature, source location
cli-anything-warp kernel compile <file.py>     # Compile kernels from file
cli-anything-warp kernel cache-info            # Cache location, size, file count
cli-anything-warp kernel cache-clear           # Clear kernel cache
```

### module — Module management
```bash
cli-anything-warp module list                  # List loaded modules
cli-anything-warp module load <file.py>        # Load Python file as module
cli-anything-warp module info <name>           # Kernels, functions, structs
```

### array — Array operations
```bash
cli-anything-warp array create --shape 10,3 --dtype float32 [--device cpu] [--fill ones]
cli-anything-warp array save --shape 10,3 --dtype float32 -o output.npy
cli-anything-warp array info <file.npy>
```

### mesh — Mesh inspection
```bash
cli-anything-warp mesh info <file.obj|.usd>
```

### volume — NanoVDB volumes
```bash
cli-anything-warp volume info <file.nvdb>
cli-anything-warp volume create --dims 32,32,32 [-o sphere.nvdb]
```

### sparse — Sparse matrices (BSR)
```bash
cli-anything-warp sparse create --rows 10 --cols 10 [--block-shape 3,3] [-o matrix.npz]
cli-anything-warp sparse info <file.npz>
```

### config — Configuration
```bash
cli-anything-warp config show
cli-anything-warp config set <key> <value>
```

### example — Example management
```bash
cli-anything-warp example list [--category core|fem|optim]
cli-anything-warp example run <name>
cli-anything-warp example show <name>
```

### export — Data export
```bash
cli-anything-warp export array --shape 10,3 -o data.npy [--format npy|csv|raw]
```

### interop — Format conversion
```bash
cli-anything-warp interop convert <input> <output>    # .npy, .npz, .csv, .raw, .pt
cli-anything-warp interop info <file>                 # Info about any data file
```

### benchmark — Performance benchmarks
```bash
cli-anything-warp benchmark array --shape 1000,3 --device cuda:0 -n 100
cli-anything-warp benchmark copy --shape 1000,3 --src cpu --dst cuda:0
cli-anything-warp benchmark memory --device cuda:0
```

### build — Build management
```bash
cli-anything-warp build status                 # Check native library status
cli-anything-warp build lib [--quick]          # Build native libraries
cli-anything-warp build docs                   # Build documentation
```

### sim — Physics simulation (warp.sim)
```bash
cli-anything-warp sim info                     # Show sim capabilities
cli-anything-warp sim create-scene -o scene.json [--gravity -9.81]
cli-anything-warp sim add-body scene.json --shape box --pos 0,2,0
cli-anything-warp sim run scene.json --steps 120 [--device cuda:0] [-o trajectory.npy]
```

### fem — Finite Element Method (warp.fem)
```bash
cli-anything-warp fem info                     # Show FEM capabilities
cli-anything-warp fem create-grid --type Grid2D --res 20
cli-anything-warp fem create-grid --type Grid3D --res 10,10,10
```

### tape — Automatic differentiation
```bash
cli-anything-warp tape info                    # Show autodiff capabilities
cli-anything-warp tape run <script.py>         # Run script with run(device) function
```

### render — Rendering & USD
```bash
cli-anything-warp render info                  # Show available renderers
cli-anything-warp render usd-create -o scene.usda
cli-anything-warp render usd-add-mesh scene.usda model.obj
cli-anything-warp render usd-info <file.usd>
```

### spatial — Spatial data structures
```bash
cli-anything-warp spatial hashgrid-create --dim 128,128,128
cli-anything-warp spatial hashgrid-build --dim 128,128,128 -n 10000 --radius 0.5
cli-anything-warp spatial bvh-create --mesh model.obj
cli-anything-warp spatial bvh-create --num-aabbs 1000
```

### session — Session state
```bash
cli-anything-warp session new [-o session.json]
cli-anything-warp session load <file.json>
```

## Agent Usage Examples

### Device discovery + benchmark
```bash
cli-anything-warp --json device list
cli-anything-warp --json benchmark memory --device cuda:0
cli-anything-warp --json benchmark array --shape 1000000 --device cuda:0 -n 50
```

### Data pipeline
```bash
cli-anything-warp --json array save --shape 100,3 --fill ones -o pos.npy
cli-anything-warp --json interop convert pos.npy pos.csv
cli-anything-warp --json interop info pos.csv
```

### Simulation workflow
```bash
cli-anything-warp --json sim create-scene -o scene.json
cli-anything-warp --json sim add-body scene.json --shape box --pos 0,5,0
cli-anything-warp --json sim add-body scene.json --shape sphere --pos 2,3,0 --size 0.3,0.3,0.3
cli-anything-warp --json sim run scene.json --steps 120 -o traj.npy
```

### Kernel development
```bash
cli-anything-warp --json kernel compile my_kernels.py
cli-anything-warp --json kernel list
cli-anything-warp --json kernel info my_kernel_name
cli-anything-warp --json kernel cache-info
```

## Interactive REPL

Run without arguments:
```bash
cli-anything-warp
```

## Shell Completion

```bash
eval "$(_CLI_ANYTHING_WARP_COMPLETE=bash_source cli-anything-warp)"
eval "$(_CLI_ANYTHING_WARP_COMPLETE=zsh_source cli-anything-warp)"
```

## Error Handling

All commands return `{"status": "error", "data": {}, "message": "..."}` on failure.

## Supported Data Types

float16, float32, float64, int8, int16, int32, int64, uint8, uint16, uint32, uint64
