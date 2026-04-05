# cli-anything-warp — Example Commands

All commands work with `--json` for machine-readable output.
Run `cli-anything-warp` with no arguments to enter the interactive REPL.

---

## Device Management

```bash
# List all CPU and GPU devices
cli-anything-warp device list

# Get detailed info about a specific device
cli-anything-warp device info cpu
cli-anything-warp device info cuda:0

# Set the default device for operations
cli-anything-warp device set-default cuda:0
```

## Arrays

```bash
# Create arrays with different shapes, types, and fill values
cli-anything-warp array create --shape 100 --dtype float32
cli-anything-warp array create --shape 10,20,3 --dtype float64 --device cuda:0
cli-anything-warp array create --shape 256,256 --dtype int32 --fill ones

# Save an array to disk
cli-anything-warp array save --shape 1000,3 --dtype float32 --fill ones -o positions.npy
cli-anything-warp array save --shape 64,64 --dtype float64 --fill random -o grid.npy

# Inspect a saved array
cli-anything-warp array info positions.npy
```

## Export & Format Conversion

```bash
# Export arrays in different formats
cli-anything-warp export array --shape 100,3 --dtype float32 --fill ones -o data.npy
cli-anything-warp export array --shape 100,3 --dtype float32 --fill ones -o data.csv --format csv
cli-anything-warp export array --shape 100,3 --dtype float32 --fill ones -o data.raw --format raw

# Convert between formats
cli-anything-warp interop convert data.npy data.csv
cli-anything-warp interop convert data.npy data.npz
cli-anything-warp interop convert data.csv data.npy

# Inspect any data file
cli-anything-warp interop info data.npy
cli-anything-warp interop info data.csv
cli-anything-warp interop info data.npz
```

## Mesh Inspection

```bash
# Inspect an OBJ mesh (vertices, triangles, bounding box)
cli-anything-warp mesh info model.obj

# Inspect a USD mesh
cli-anything-warp mesh info scene.usd
```

## NanoVDB Volumes

```bash
# Create a sphere SDF volume and save to disk
cli-anything-warp volume create --dims 32,32,32 -o sphere.nvdb
cli-anything-warp volume create --dims 64,64,64 --voxel-size 0.5 -o hires_sphere.nvdb

# Inspect an existing volume file
cli-anything-warp volume info sphere.nvdb
```

## Sparse Matrices

```bash
# Create a zero BSR sparse matrix
cli-anything-warp sparse create --rows 100 --cols 100
cli-anything-warp sparse create --rows 50 --cols 50 --block-shape 3,3 -o stiffness.npz

# Inspect a saved sparse matrix
cli-anything-warp sparse info stiffness.npz
```

## Configuration

```bash
# Show all Warp configuration values
cli-anything-warp config show

# Modify configuration
cli-anything-warp config set mode release
cli-anything-warp config set verbose true
cli-anything-warp config set max_unroll 32
cli-anything-warp config set enable_backward false
```

## Kernel & Module Management

```bash
# List all loaded kernels
cli-anything-warp kernel list

# Get info about a specific kernel (after loading a file)
cli-anything-warp kernel info my_kernel_name

# Compile kernels from a Python file
cli-anything-warp kernel compile my_simulation.py

# Kernel cache management
cli-anything-warp kernel cache-info
cli-anything-warp kernel cache-clear

# List all loaded modules
cli-anything-warp module list

# Load a Python file and inspect its contents
cli-anything-warp module load my_simulation.py
cli-anything-warp module info my_simulation
```

## Examples

```bash
# List all available Warp examples
cli-anything-warp example list

# Filter by category
cli-anything-warp example list --category core
cli-anything-warp example list --category fem
cli-anything-warp example list --category optim

# Run an example
cli-anything-warp example run example_sph
cli-anything-warp example run example_dem

# View example source code
cli-anything-warp example show example_sph
```

## Benchmarking

```bash
# Benchmark array creation on CPU vs GPU
cli-anything-warp benchmark array --shape 1000000 --device cpu -n 100
cli-anything-warp benchmark array --shape 1000000 --device cuda:0 -n 100

# Benchmark different data types
cli-anything-warp benchmark array --shape 1000000,3 --dtype float32 --device cuda:0
cli-anything-warp benchmark array --shape 1000000,3 --dtype float64 --device cuda:0

# Benchmark CPU-to-GPU copy
cli-anything-warp benchmark copy --shape 1000000,3 --src cpu --dst cuda:0 -n 50

# Show device memory info
cli-anything-warp benchmark memory --device cpu
cli-anything-warp benchmark memory --device cuda:0
```

## Build Management

```bash
# Check if native libraries are built
cli-anything-warp build status

# Build native libraries (from Warp repo)
cli-anything-warp build lib
cli-anything-warp build lib --quick

# Build documentation
cli-anything-warp build docs
```

## Physics Simulation

```bash
# Check simulation capabilities
cli-anything-warp sim info

# Create a scene, add bodies, run
cli-anything-warp sim create-scene -o scene.json
cli-anything-warp sim create-scene -o scene.json --gravity -9.81 --dt 0.008

cli-anything-warp sim add-body scene.json --shape box --pos 0,5,0 --mass 2.0
cli-anything-warp sim add-body scene.json --shape sphere --pos 3,3,0 --size 0.3,0.3,0.3
cli-anything-warp sim add-body scene.json --shape capsule --pos -2,4,0 --size 0.2,0.5,0.2

cli-anything-warp sim run scene.json --steps 120 --device cpu
cli-anything-warp sim run scene.json --steps 240 --device cuda:0 -o trajectory.npy
```

## Finite Element Method

```bash
# Check FEM capabilities
cli-anything-warp fem info

# Create FEM grids
cli-anything-warp fem create-grid --type Grid2D --res 20
cli-anything-warp fem create-grid --type Grid2D --res 50,30
cli-anything-warp fem create-grid --type Grid3D --res 10,10,10
```

## Automatic Differentiation

```bash
# Check autodiff capabilities
cli-anything-warp tape info

# Run a gradient script (must define a run(device) function)
cli-anything-warp tape run my_optimization.py
cli-anything-warp tape run my_optimization.py --device cuda:0
```

## Rendering & USD

```bash
# Check available renderers
cli-anything-warp render info

# Create a USD stage
cli-anything-warp render usd-create -o scene.usda
cli-anything-warp render usd-create -o scene.usda --up-axis Z --fps 30

# Add a mesh to a USD stage
cli-anything-warp render usd-add-mesh scene.usda model.obj
cli-anything-warp render usd-add-mesh scene.usda robot.obj --prim-path /root/robot

# Inspect a USD file
cli-anything-warp render usd-info scene.usda
```

## Spatial Data Structures

```bash
# Create a hash grid
cli-anything-warp spatial hashgrid-create --dim 128,128,128
cli-anything-warp spatial hashgrid-create --dim 256,256,256 --device cuda:0

# Build a hash grid with random points
cli-anything-warp spatial hashgrid-build --dim 128,128,128 -n 10000 --radius 0.5
cli-anything-warp spatial hashgrid-build --dim 64,64,64 -n 50000 --radius 1.0 --device cuda:0

# Create a BVH from a mesh
cli-anything-warp spatial bvh-create --mesh model.obj
cli-anything-warp spatial bvh-create --mesh model.obj --device cuda:0

# Create a BVH from random AABBs
cli-anything-warp spatial bvh-create --num-aabbs 5000
```

## Session Management

```bash
# Create and save a session
cli-anything-warp session new -o my_session.json

# Load a previous session
cli-anything-warp session load my_session.json
```

---

## JSON Mode (for AI agents)

Append `--json` before any command to get structured output:

```bash
cli-anything-warp --json device list
cli-anything-warp --json benchmark array --shape 1000000 --device cuda:0 -n 50
cli-anything-warp --json sim run scene.json --steps 60

# Pipe JSON to other tools
cli-anything-warp --json device list | jq '.data.devices[].alias'
cli-anything-warp --json config show | jq '.data.version'
```

## Shell Completion

```bash
# Bash
eval "$(_CLI_ANYTHING_WARP_COMPLETE=bash_source cli-anything-warp)"

# Zsh
eval "$(_CLI_ANYTHING_WARP_COMPLETE=zsh_source cli-anything-warp)"

# Fish
eval "$(_CLI_ANYTHING_WARP_COMPLETE=fish_source cli-anything-warp)"
```
