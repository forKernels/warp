"""cli-anything-warp: CLI harness for NVIDIA Warp.

Main CLI entry point using Click with REPL support.
"""

import json
import sys

import click

from cli_anything.warp import __version__

# ── JSON output helper ───────────────────────────────────────────────

_json_mode = False


def _parse_shape(shape_str):
    """Parse a shape string like '10,20,3' into a tuple of ints."""
    return tuple(int(x.strip()) for x in shape_str.split(","))


def _output(result):
    """Output a result dict in the appropriate format."""
    if _json_mode:
        click.echo(json.dumps(result, indent=2, default=str))
    else:
        status = result.get("status", "ok")
        message = result.get("message", "")
        data = result.get("data", {})

        if status == "error":
            click.secho(f"  ✗ {message}", fg="red", err=True)
        else:
            click.secho(f"  ✓ {message}", fg="green")

        if data and not _json_mode:
            for key, value in data.items():
                if isinstance(value, (list, dict)):
                    if isinstance(value, list) and value and isinstance(value[0], dict):
                        _print_dict_list(value)
                    else:
                        click.secho(f"    {key}: {json.dumps(value, default=str)}", fg="white")
                else:
                    click.secho(f"    {key}: {value}", fg="white")


def _print_dict_list(items):
    """Print a list of dicts as a table."""
    if not items:
        return
    keys = list(items[0].keys())
    widths = {k: max(len(k), max(len(str(item.get(k, ""))) for item in items)) for k in keys}
    header = "    " + " │ ".join(f"{k:<{widths[k]}}" for k in keys)
    sep = "    " + "───".join("─" * widths[k] for k in keys)
    click.secho(header, fg="cyan")
    click.echo(sep)
    for item in items:
        row = "    " + " │ ".join(f"{str(item.get(k, '')):<{widths[k]}}" for k in keys)
        click.echo(row)


# ── Main CLI group ───────────────────────────────────────────────────

@click.group(invoke_without_command=True)
@click.option("--json", "use_json", is_flag=True, help="Output in JSON format for machine parsing.")
@click.option("--version", is_flag=True, help="Show version.")
@click.pass_context
def cli(ctx, use_json, version):
    """cli-anything-warp: Command-line interface for NVIDIA Warp.

    A CLI harness that exposes Warp's Python API for AI agents and automation.
    Supports device management, kernel inspection, array operations, mesh/volume
    inspection, simulation, FEM, benchmarking, and more.
    """
    global _json_mode
    _json_mode = use_json
    ctx.ensure_object(dict)

    if version:
        if _json_mode:
            click.echo(json.dumps({"version": __version__}))
        else:
            click.echo(f"cli-anything-warp v{__version__}")
        ctx.exit()
        return

    if ctx.invoked_subcommand is None:
        ctx.invoke(repl)


# ── Device commands ──────────────────────────────────────────────────

@cli.group()
def device():
    """Device discovery and management."""


@device.command("list")
def device_list():
    """List all available Warp devices."""
    from cli_anything.warp.core.device import cmd_device_list
    _output(cmd_device_list())


@device.command("info")
@click.argument("name")
def device_info(name):
    """Show detailed info about a device (e.g. cpu, cuda:0)."""
    from cli_anything.warp.core.device import cmd_device_info
    _output(cmd_device_info(name))


@device.command("set-default")
@click.argument("name")
def device_set_default(name):
    """Set the default Warp device."""
    from cli_anything.warp.core.device import cmd_device_set_default
    _output(cmd_device_set_default(name))


# ── Kernel commands ──────────────────────────────────────────────────

@cli.group()
def kernel():
    """Kernel inspection and cache management."""


@kernel.command("list")
def kernel_list():
    """List all loaded kernels."""
    from cli_anything.warp.core.kernel import cmd_kernel_list
    _output(cmd_kernel_list())


@kernel.command("info")
@click.argument("name")
def kernel_info(name):
    """Show detailed info about a kernel."""
    from cli_anything.warp.core.kernel import cmd_kernel_info
    _output(cmd_kernel_info(name))


@kernel.command("compile")
@click.argument("file_path")
def kernel_compile(file_path):
    """Compile all kernels in a Python file."""
    from cli_anything.warp.core.kernel import cmd_kernel_compile
    _output(cmd_kernel_compile(file_path))


@kernel.command("cache-info")
def kernel_cache_info():
    """Show kernel cache location and size."""
    from cli_anything.warp.core.kernel import cmd_kernel_cache_info
    _output(cmd_kernel_cache_info())


@kernel.command("cache-clear")
def kernel_cache_clear():
    """Clear the kernel cache."""
    from cli_anything.warp.core.kernel import cmd_kernel_cache_clear
    _output(cmd_kernel_cache_clear())


# ── Module commands ──────────────────────────────────────────────────

@cli.group()
def module():
    """Module loading and inspection."""


@module.command("list")
def module_list():
    """List all loaded Warp modules."""
    from cli_anything.warp.core.module import cmd_module_list
    _output(cmd_module_list())


@module.command("load")
@click.argument("file_path")
def module_load(file_path):
    """Load a Python file as a Warp module."""
    from cli_anything.warp.core.module import cmd_module_load
    _output(cmd_module_load(file_path))


@module.command("info")
@click.argument("name")
def module_info(name):
    """Show details about a loaded module."""
    from cli_anything.warp.core.module import cmd_module_info
    _output(cmd_module_info(name))


# ── Array commands ───────────────────────────────────────────────────

@cli.group()
def array():
    """Array creation, inspection, and I/O."""


@array.command("create")
@click.option("--shape", required=True, help="Array shape (e.g. '100' or '10,20,3').")
@click.option("--dtype", default="float32", help="Data type.")
@click.option("--device", default="cpu", help="Device.")
@click.option("--fill", default=None, help="Fill value (zeros, ones, random, or a number).")
def array_create(shape, dtype, device, fill):
    """Create a Warp array."""
    from cli_anything.warp.core.array import cmd_array_create
    _output(cmd_array_create(_parse_shape(shape), dtype, device, fill))


@array.command("save")
@click.option("--shape", required=True, help="Array shape.")
@click.option("--dtype", default="float32", help="Data type.")
@click.option("--device", default="cpu", help="Device.")
@click.option("--fill", default=None, help="Fill value.")
@click.option("-o", "--output", required=True, help="Output .npy file path.")
def array_save(shape, dtype, device, fill, output):
    """Create an array and save to .npy file."""
    from cli_anything.warp.core.array import cmd_array_save
    _output(cmd_array_save(_parse_shape(shape), dtype, device, fill, output))


@array.command("info")
@click.argument("file_path")
def array_info(file_path):
    """Show info about a saved .npy array file."""
    from cli_anything.warp.core.array import cmd_array_info
    _output(cmd_array_info(file_path))


# ── Mesh commands ────────────────────────────────────────────────────

@cli.group()
def mesh():
    """Mesh loading and inspection."""


@mesh.command("info")
@click.argument("file_path")
def mesh_info(file_path):
    """Show info about a mesh file (.obj, .usd)."""
    from cli_anything.warp.core.mesh import cmd_mesh_info
    _output(cmd_mesh_info(file_path))


# ── Volume commands ──────────────────────────────────────────────────

@cli.group()
def volume():
    """NanoVDB volume operations."""


@volume.command("info")
@click.argument("file_path")
def volume_info(file_path):
    """Show info about a NanoVDB volume file."""
    from cli_anything.warp.core.volume import cmd_volume_info
    _output(cmd_volume_info(file_path))


@volume.command("create")
@click.option("--dims", required=True, help="Volume dimensions (e.g. '32,32,32').")
@click.option("--voxel-size", default=1.0, type=float, help="Voxel size.")
@click.option("--device", default="cpu", help="Device.")
@click.option("-o", "--output", default=None, help="Output .nvdb file path.")
def volume_create(dims, voxel_size, device, output):
    """Create a sphere SDF volume."""
    from cli_anything.warp.core.volume import cmd_volume_create
    _output(cmd_volume_create(_parse_shape(dims), voxel_size, 0.0, device, output))


# ── Sparse commands ──────────────────────────────────────────────────

@cli.group()
def sparse():
    """Sparse matrix operations."""


@sparse.command("create")
@click.option("--rows", required=True, type=int, help="Block rows.")
@click.option("--cols", required=True, type=int, help="Block columns.")
@click.option("--block-shape", default="1,1", help="Block shape (e.g. '3,3').")
@click.option("--device", default="cpu", help="Device.")
@click.option("-o", "--output", default=None, help="Output .npz file.")
def sparse_create(rows, cols, block_shape, device, output):
    """Create a zero BSR sparse matrix."""
    from cli_anything.warp.core.sparse import cmd_sparse_create
    bs = tuple(int(x) for x in block_shape.split(","))
    _output(cmd_sparse_create(rows, cols, bs, device, output))


@sparse.command("info")
@click.argument("file_path")
def sparse_info(file_path):
    """Show info about a saved sparse matrix (.npz)."""
    from cli_anything.warp.core.sparse import cmd_sparse_info
    _output(cmd_sparse_info(file_path))


# ── Config commands ──────────────────────────────────────────────────

@cli.group()
def config():
    """Warp configuration management."""


@config.command("show")
def config_show():
    """Show current Warp configuration."""
    from cli_anything.warp.core.config import cmd_config_show
    _output(cmd_config_show())


@config.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key, value):
    """Set a Warp configuration value."""
    from cli_anything.warp.core.config import cmd_config_set
    _output(cmd_config_set(key, value))


# ── Example commands ─────────────────────────────────────────────────

@cli.group()
def example():
    """Warp example management."""


@example.command("list")
@click.option("--category", default=None, help="Filter by category.")
def example_list(category):
    """List available Warp examples."""
    from cli_anything.warp.core.example import cmd_example_list
    _output(cmd_example_list(category))


@example.command("run")
@click.argument("name")
def example_run(name):
    """Run a Warp example by name or module path."""
    from cli_anything.warp.core.example import cmd_example_run
    _output(cmd_example_run(name))


@example.command("show")
@click.argument("name")
def example_show(name):
    """Show source code of an example."""
    from cli_anything.warp.core.example import cmd_example_show
    result = cmd_example_show(name)
    if _json_mode:
        click.echo(json.dumps(result, indent=2, default=str))
    elif result["status"] == "ok":
        click.secho(f"  ✓ {result['message']}", fg="green")
        click.echo(result["data"]["source"])
    else:
        click.secho(f"  ✗ {result['message']}", fg="red", err=True)


# ── Export commands ──────────────────────────────────────────────────

@cli.group()
def export():
    """Export Warp data to files."""


@export.command("array")
@click.option("--shape", required=True, help="Array shape.")
@click.option("--dtype", default="float32", help="Data type.")
@click.option("--device", default="cpu", help="Device.")
@click.option("--fill", default=None, help="Fill value.")
@click.option("-o", "--output", required=True, help="Output file path.")
@click.option("--format", "fmt", default="npy", help="Format: npy, csv, raw.")
def export_array(shape, dtype, device, fill, output, fmt):
    """Export a Warp array to file (npy, csv, raw)."""
    from cli_anything.warp.core.export import cmd_export_array
    _output(cmd_export_array(_parse_shape(shape), dtype, device, fill, output, fmt))


# ── Interop commands ─────────────────────────────────────────────────

@cli.group()
def interop():
    """Convert between array/data formats."""


@interop.command("convert")
@click.argument("input_path")
@click.argument("output_path")
@click.option("--format", "output_format", default=None, help="Output format override.")
def interop_convert(input_path, output_path, output_format):
    """Convert an array file between formats (.npy, .npz, .csv, .raw, .pt)."""
    from cli_anything.warp.core.interop import cmd_interop_convert
    _output(cmd_interop_convert(input_path, output_path, output_format))


@interop.command("info")
@click.argument("file_path")
def interop_info(file_path):
    """Show info about any supported data file."""
    from cli_anything.warp.core.interop import cmd_interop_info
    _output(cmd_interop_info(file_path))


# ── Benchmark commands ───────────────────────────────────────────────

@cli.group()
def benchmark():
    """Benchmark Warp operations."""


@benchmark.command("array")
@click.option("--shape", required=True, help="Array shape.")
@click.option("--dtype", default="float32", help="Data type.")
@click.option("--device", default="cpu", help="Device.")
@click.option("--iterations", "-n", default=100, type=int, help="Number of iterations.")
def benchmark_array(shape, dtype, device, iterations):
    """Benchmark array creation."""
    from cli_anything.warp.core.benchmark import cmd_benchmark_array
    _output(cmd_benchmark_array(_parse_shape(shape), dtype, device, iterations))


@benchmark.command("copy")
@click.option("--shape", required=True, help="Array shape.")
@click.option("--dtype", default="float32", help="Data type.")
@click.option("--src", default="cpu", help="Source device.")
@click.option("--dst", default="cuda:0", help="Destination device.")
@click.option("--iterations", "-n", default=100, type=int, help="Number of iterations.")
def benchmark_copy(shape, dtype, src, dst, iterations):
    """Benchmark device-to-device array copy."""
    from cli_anything.warp.core.benchmark import cmd_benchmark_copy
    _output(cmd_benchmark_copy(_parse_shape(shape), dtype, src, dst, iterations))


@benchmark.command("memory")
@click.option("--device", default="cuda:0", help="Device.")
def benchmark_memory(device):
    """Show memory usage on a device."""
    from cli_anything.warp.core.benchmark import cmd_benchmark_memory
    _output(cmd_benchmark_memory(device))


# ── Build commands ───────────────────────────────────────────────────

@cli.group()
def build():
    """Build native libraries and documentation."""


@build.command("status")
def build_status():
    """Check if native libraries are built."""
    from cli_anything.warp.core.build import cmd_build_status
    _output(cmd_build_status())


@build.command("lib")
@click.option("--quick", is_flag=True, help="Quick build (requires CUDA driver >= toolkit).")
def build_lib(quick):
    """Build native Warp libraries."""
    from cli_anything.warp.core.build import cmd_build_lib
    _output(cmd_build_lib(quick))


@build.command("docs")
def build_docs():
    """Build Warp documentation."""
    from cli_anything.warp.core.build import cmd_build_docs
    _output(cmd_build_docs())


# ── Simulation commands ──────────────────────────────────────────────

@cli.group()
def sim():
    """Physics simulation (warp.sim)."""


@sim.command("info")
def sim_info():
    """Show simulation module capabilities."""
    from cli_anything.warp.core.sim import cmd_sim_info
    _output(cmd_sim_info())


@sim.command("create-scene")
@click.option("-o", "--output", required=True, help="Output scene JSON path.")
@click.option("--gravity", default=-9.81, type=float, help="Gravity (m/s^2).")
@click.option("--dt", default=1.0/60.0, type=float, help="Time step.")
def sim_create_scene(output, gravity, dt):
    """Create an empty simulation scene."""
    from cli_anything.warp.core.sim import cmd_sim_create_scene
    _output(cmd_sim_create_scene(output, gravity, dt))


@sim.command("add-body")
@click.argument("scene_path")
@click.option("--shape", default="box", help="Shape: box, sphere, capsule.")
@click.option("--pos", default="0,1,0", help="Position (x,y,z).")
@click.option("--size", default="0.5,0.5,0.5", help="Dimensions.")
@click.option("--mass", default=1.0, type=float, help="Body mass.")
def sim_add_body(scene_path, shape, pos, size, mass):
    """Add a rigid body to a scene."""
    from cli_anything.warp.core.sim import cmd_sim_add_body
    pos_t = tuple(float(x) for x in pos.split(","))
    size_t = tuple(float(x) for x in size.split(","))
    _output(cmd_sim_add_body(scene_path, shape, pos_t, size_t, mass))


@sim.command("run")
@click.argument("scene_path")
@click.option("--steps", "-n", default=60, type=int, help="Number of steps.")
@click.option("--device", default="cpu", help="Device.")
@click.option("-o", "--output", default=None, help="Save trajectory as .npy.")
def sim_run(scene_path, steps, device, output):
    """Run a simulation from a scene file."""
    from cli_anything.warp.core.sim import cmd_sim_run
    _output(cmd_sim_run(scene_path, steps, device, output))


# ── FEM commands ─────────────────────────────────────────────────────

@cli.group()
def fem():
    """Finite Element Method (warp.fem)."""


@fem.command("info")
def fem_info():
    """Show FEM module capabilities."""
    from cli_anything.warp.core.fem import cmd_fem_info
    _output(cmd_fem_info())


@fem.command("create-grid")
@click.option("--type", "grid_type", default="Grid2D", help="Grid type: Grid2D, Grid3D.")
@click.option("--res", default=None, help="Resolution (int or x,y or x,y,z).")
@click.option("--device", default="cpu", help="Device.")
def fem_create_grid(grid_type, res, device):
    """Create a FEM grid geometry."""
    from cli_anything.warp.core.fem import cmd_fem_create_grid
    if res:
        parts = [int(x) for x in res.split(",")]
        res = parts[0] if len(parts) == 1 else tuple(parts)
    _output(cmd_fem_create_grid(grid_type, res, device))


# ── Tape commands ────────────────────────────────────────────────────

@cli.group()
def tape():
    """Automatic differentiation (wp.Tape)."""


@tape.command("info")
def tape_info():
    """Show autodiff capabilities."""
    from cli_anything.warp.core.tape import cmd_tape_info
    _output(cmd_tape_info())


@tape.command("run")
@click.argument("file_path")
@click.option("--device", default="cpu", help="Device.")
def tape_run(file_path, device):
    """Run a tape script (must define run(device) function)."""
    from cli_anything.warp.core.tape import cmd_tape_run
    _output(cmd_tape_run(file_path, device))


# ── Render commands ──────────────────────────────────────────────────

@cli.group()
def render():
    """Rendering and USD scene management."""


@render.command("info")
def render_info():
    """Show available renderers."""
    from cli_anything.warp.core.render import cmd_render_info
    _output(cmd_render_info())


@render.command("usd-create")
@click.option("-o", "--output", required=True, help="Output USD file path.")
@click.option("--up-axis", default="Y", help="Up axis (X, Y, Z).")
@click.option("--fps", default=60, type=int, help="Frames per second.")
def render_usd_create(output, up_axis, fps):
    """Create a new USD stage."""
    from cli_anything.warp.core.render import cmd_render_usd_create
    _output(cmd_render_usd_create(output, up_axis, fps))


@render.command("usd-add-mesh")
@click.argument("stage_path")
@click.argument("mesh_path")
@click.option("--prim-path", default="/root/mesh", help="USD prim path.")
def render_usd_add_mesh(stage_path, mesh_path, prim_path):
    """Add an OBJ mesh to a USD stage."""
    from cli_anything.warp.core.render import cmd_render_usd_add_mesh
    _output(cmd_render_usd_add_mesh(stage_path, mesh_path, prim_path))


@render.command("usd-info")
@click.argument("file_path")
def render_usd_info(file_path):
    """Show info about a USD file."""
    from cli_anything.warp.core.render import cmd_render_usd_info
    _output(cmd_render_usd_info(file_path))


# ── Spatial commands ─────────────────────────────────────────────────

@cli.group()
def spatial():
    """Spatial data structures (HashGrid, BVH)."""


@spatial.command("hashgrid-create")
@click.option("--dim", default="128,128,128", help="Grid dimensions (x,y,z).")
@click.option("--device", default="cpu", help="Device.")
def spatial_hashgrid_create(dim, device):
    """Create a hash grid."""
    from cli_anything.warp.core.spatial import cmd_hashgrid_create
    dims = [int(x) for x in dim.split(",")]
    _output(cmd_hashgrid_create(dims[0], dims[1], dims[2], device))


@spatial.command("hashgrid-build")
@click.option("--dim", default="128,128,128", help="Grid dimensions.")
@click.option("--points", "-n", default=1000, type=int, help="Number of random points.")
@click.option("--radius", default=0.1, type=float, help="Cell radius.")
@click.option("--device", default="cpu", help="Device.")
def spatial_hashgrid_build(dim, points, radius, device):
    """Create and build a hash grid with random points."""
    from cli_anything.warp.core.spatial import cmd_hashgrid_build
    dims = [int(x) for x in dim.split(",")]
    _output(cmd_hashgrid_build(dims[0], dims[1], dims[2], points, radius, device))


@spatial.command("bvh-create")
@click.option("--mesh", "mesh_path", default=None, help="OBJ mesh file.")
@click.option("--num-aabbs", "-n", default=None, type=int, help="Random AABBs (if no mesh).")
@click.option("--device", default="cpu", help="Device.")
def spatial_bvh_create(mesh_path, num_aabbs, device):
    """Create a BVH from a mesh or random AABBs."""
    from cli_anything.warp.core.spatial import cmd_bvh_create
    _output(cmd_bvh_create(mesh_path, num_aabbs, device))


# ── Session commands ─────────────────────────────────────────────────

@cli.group()
def session():
    """Session state management."""


@session.command("new")
@click.option("-o", "--output", default=None, help="Output file for session.")
def session_new(output):
    """Create a new session."""
    from cli_anything.warp.core.session import cmd_session_new
    _output(cmd_session_new(output))


@session.command("load")
@click.argument("file_path")
def session_load(file_path):
    """Load a session from file."""
    from cli_anything.warp.core.session import cmd_session_load
    _output(cmd_session_load(file_path))


# ── REPL ─────────────────────────────────────────────────────────────

@cli.command(hidden=True)
def repl():
    """Interactive REPL mode (default when no subcommand given)."""
    from cli_anything.warp.utils.repl_skin import ReplSkin

    skin = ReplSkin("warp", version=__version__)
    skin.print_banner()

    pt_session = skin.create_prompt_session()

    commands_help = {
        "device list|info|set-default": "Device management",
        "kernel list|info|compile|cache-info|cache-clear": "Kernel inspection & cache",
        "module list|load|info": "Module management",
        "array create|save|info": "Array operations",
        "mesh info <file>": "Mesh inspection",
        "volume info|create": "NanoVDB volumes",
        "sparse create|info": "Sparse matrices",
        "config show|set": "Configuration",
        "example list|run|show": "Example management",
        "export array": "Export data to files",
        "interop convert|info": "Format conversion",
        "benchmark array|copy|memory": "Performance benchmarks",
        "build status|lib|docs": "Build management",
        "sim info|create-scene|add-body|run": "Physics simulation",
        "fem info|create-grid": "Finite Element Method",
        "tape info|run": "Automatic differentiation",
        "render info|usd-create|usd-add-mesh|usd-info": "Rendering & USD",
        "spatial hashgrid-*|bvh-*": "Spatial data structures",
        "help": "Show this help",
        "quit / exit": "Exit the REPL",
    }

    while True:
        try:
            line = skin.get_input(pt_session)
            if not line:
                continue

            if line in ("quit", "exit", "q"):
                skin.print_goodbye()
                break

            if line == "help":
                skin.help(commands_help)
                continue

            args = line.split()
            try:
                cli.main(args=args, standalone_mode=False)
            except click.exceptions.UsageError as e:
                skin.error(str(e))
            except SystemExit:
                pass
            except Exception as e:
                skin.error(str(e))

        except (KeyboardInterrupt, EOFError):
            skin.print_goodbye()
            break


# ── Shell completion ─────────────────────────────────────────────────
# Click provides built-in shell completion. Enable with:
#   eval "$(_CLI_ANYTHING_WARP_COMPLETE=bash_source cli-anything-warp)"
#   eval "$(_CLI_ANYTHING_WARP_COMPLETE=zsh_source cli-anything-warp)"
#   eval "$(_CLI_ANYTHING_WARP_COMPLETE=fish_source cli-anything-warp)"


# ── Entry point ──────────────────────────────────────────────────────

def main():
    cli()


if __name__ == "__main__":
    main()
