"""Warp backend — wraps the Warp Python library for CLI use.

This module handles importing and initializing Warp, providing a clean
interface for the CLI to access Warp functionality without import-time
side effects.
"""

import sys

_wp = None


def get_warp():
    """Get the initialized Warp module.

    Returns:
        The warp module, initialized and ready to use.

    Raises:
        RuntimeError: If Warp is not installed.
    """
    global _wp
    if _wp is not None:
        return _wp

    try:
        import importlib
        import os

        # Re-use a previously loaded real warp module if available.
        if "warp" in sys.modules:
            candidate = sys.modules["warp"]
            if hasattr(candidate, "get_devices"):
                _wp = candidate
                return _wp

        wp = importlib.import_module("warp")

        # If the wrong "warp" got loaded (e.g. cli_anything.warp leaked into
        # sys.modules as "warp" during pytest collection), load from site-packages.
        if not hasattr(wp, "get_devices"):
            sp = os.path.join(
                sys.prefix, "lib",
                f"python{sys.version_info.major}.{sys.version_info.minor}",
                "site-packages", "warp", "__init__.py",
            )
            if os.path.isfile(sp):
                spec = importlib.util.spec_from_file_location(
                    "warp", sp,
                    submodule_search_locations=[os.path.dirname(sp)],
                )
                wp = importlib.util.module_from_spec(spec)
                sys.modules["warp"] = wp
                spec.loader.exec_module(wp)

        if not hasattr(wp, "get_devices"):
            raise ImportError(
                "Found a 'warp' module but it's not the warp-lang library. "
                "Ensure warp-lang is installed: pip install warp-lang"
            )

        # Suppress Warp init banner from stdout so it doesn't
        # pollute JSON output. Redirect to stderr temporarily.
        if hasattr(wp, "init"):
            _orig_stdout = sys.stdout
            sys.stdout = sys.stderr
            try:
                wp.init()
            finally:
                sys.stdout = _orig_stdout
        _wp = wp
        return _wp
    except ImportError:
        raise RuntimeError(
            "Warp is not installed. Install it with:\n"
            "  pip install warp-lang\n"
            "Or from source:\n"
            "  cd /path/to/warp && pip install -e ."
        )


def get_warp_version():
    """Get the Warp version string."""
    wp = get_warp()
    return wp.config.version


def get_warp_config():
    """Get Warp configuration as a dict."""
    wp = get_warp()
    cfg = wp.config
    return {
        "version": cfg.version,
        "mode": cfg.mode,
        "verbose": cfg.verbose,
        "verify_fp": cfg.verify_fp,
        "verify_cuda": cfg.verify_cuda,
        "cache_kernels": cfg.cache_kernels,
        "kernel_cache_dir": cfg.kernel_cache_dir,
        "cuda_output": getattr(cfg, "cuda_output", None),
        "ptx_target_arch": getattr(cfg, "ptx_target_arch", None),
        "llvm_cuda": getattr(cfg, "llvm_cuda", None),
        "max_unroll": cfg.max_unroll,
        "enable_backward": cfg.enable_backward,
    }


def list_devices():
    """List all available Warp devices.

    Returns:
        List of dicts with device info.
    """
    wp = get_warp()
    devices = []
    for d in wp.get_devices():
        info = {
            "alias": d.alias,
            "name": getattr(d, "name", d.alias),
            "is_cuda": d.is_cuda,
            "is_cpu": not d.is_cuda,
            "is_primary": getattr(d, "is_primary", False),
        }
        if d.is_cuda:
            info.update({
                "arch": getattr(d, "arch", None),
                "pci_bus_id": getattr(d, "pci_bus_id", None),
                "total_memory": getattr(d, "total_memory", None),
            })
        devices.append(info)
    return devices


def get_device_info(device_name):
    """Get detailed info about a specific device.

    Args:
        device_name: Device alias like 'cpu', 'cuda:0'.

    Returns:
        Dict with detailed device information.
    """
    wp = get_warp()
    d = wp.get_device(device_name)
    info = {
        "alias": d.alias,
        "name": getattr(d, "name", d.alias),
        "is_cuda": d.is_cuda,
        "is_cpu": not d.is_cuda,
        "is_primary": getattr(d, "is_primary", False),
    }
    if d.is_cuda:
        info.update({
            "arch": getattr(d, "arch", None),
            "pci_bus_id": getattr(d, "pci_bus_id", None),
            "total_memory": getattr(d, "total_memory", None),
            "is_uva": getattr(d, "is_uva", None),
            "is_mempool_supported": getattr(d, "is_mempool_supported", None),
        })
    return info


def list_examples():
    """List available Warp examples.

    Returns:
        List of dicts with example info (name, category, path).
    """
    import importlib
    import pkgutil
    from pathlib import Path

    wp = get_warp()
    examples_dir = Path(wp.__path__[0]) / "examples"

    results = []
    if not examples_dir.is_dir():
        return results

    for subdir in sorted(examples_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("_"):
            continue
        category = subdir.name
        for f in sorted(subdir.glob("example_*.py")):
            name = f.stem
            results.append({
                "name": name,
                "category": category,
                "module": f"warp.examples.{category}.{name}",
                "path": str(f),
            })

    return results


def run_example(module_name):
    """Run a Warp example by module name.

    Args:
        module_name: Full module path like 'warp.examples.core.example_sph'.

    Returns:
        Dict with run result.
    """
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", module_name],
        capture_output=True,
        text=True,
        timeout=300,
    )
    return {
        "module": module_name,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def create_array(shape, dtype="float32", device="cpu", fill=None):
    """Create a Warp array.

    Args:
        shape: Tuple of dimensions.
        dtype: Data type string.
        device: Device alias.
        fill: Fill value (None=zeros, 'ones', 'random', or a number).

    Returns:
        Dict describing the created array (not the array itself — CLI boundary).
    """
    import numpy as np

    wp = get_warp()
    dtype_map = {
        "float16": wp.float16,
        "float32": wp.float32,
        "float64": wp.float64,
        "int8": wp.int8,
        "int16": wp.int16,
        "int32": wp.int32,
        "int64": wp.int64,
        "uint8": wp.uint8,
        "uint16": wp.uint16,
        "uint32": wp.uint32,
        "uint64": wp.uint64,
    }
    wp_dtype = dtype_map.get(dtype)
    if wp_dtype is None:
        raise ValueError(f"Unknown dtype '{dtype}'. Supported: {list(dtype_map.keys())}")

    if fill is None or fill == "zeros":
        arr = wp.zeros(shape, dtype=wp_dtype, device=device)
    elif fill == "ones":
        arr = wp.ones(shape, dtype=wp_dtype, device=device)
    elif fill == "random":
        np_arr = np.random.rand(*shape).astype(np.float32 if dtype == "float32" else np.float64)
        arr = wp.array(np_arr, dtype=wp_dtype, device=device)
    else:
        arr = wp.full(shape, fill_value=float(fill), dtype=wp_dtype, device=device)

    return {
        "shape": list(arr.shape),
        "dtype": dtype,
        "device": str(arr.device),
        "size": arr.size,
        "ndim": arr.ndim,
    }


def save_array_numpy(shape, dtype, device, fill, output_path):
    """Create an array and save it as a NumPy .npy file.

    Args:
        shape: Tuple of dimensions.
        dtype: Data type string.
        device: Device alias.
        fill: Fill value.
        output_path: Path to save .npy file.

    Returns:
        Dict with save result.
    """
    import numpy as np

    wp = get_warp()
    info = create_array(shape, dtype, device, fill)

    dtype_map = {
        "float16": wp.float16, "float32": wp.float32, "float64": wp.float64,
        "int8": wp.int8, "int16": wp.int16, "int32": wp.int32, "int64": wp.int64,
        "uint8": wp.uint8, "uint16": wp.uint16, "uint32": wp.uint32, "uint64": wp.uint64,
    }
    wp_dtype = dtype_map[dtype]

    if fill is None or fill == "zeros":
        arr = wp.zeros(shape, dtype=wp_dtype, device=device)
    elif fill == "ones":
        arr = wp.ones(shape, dtype=wp_dtype, device=device)
    else:
        arr = wp.full(shape, fill_value=float(fill), dtype=wp_dtype, device=device)

    np_arr = arr.numpy()
    np.save(output_path, np_arr)

    import os
    return {
        "path": output_path,
        "shape": info["shape"],
        "dtype": dtype,
        "file_size": os.path.getsize(output_path),
    }


def load_mesh_info(file_path):
    """Load a mesh file and return info about it.

    Args:
        file_path: Path to OBJ or USD mesh file.

    Returns:
        Dict with mesh info (vertices, faces, bounds).
    """
    import numpy as np
    from pathlib import Path

    ext = Path(file_path).suffix.lower()
    if ext == ".obj":
        return _load_obj_info(file_path)
    elif ext in (".usd", ".usda", ".usdc"):
        return _load_usd_info(file_path)
    else:
        raise ValueError(f"Unsupported mesh format: {ext}. Supported: .obj, .usd, .usda, .usdc")


def _load_obj_info(file_path):
    """Parse an OBJ file and return mesh info."""
    import numpy as np

    vertices = []
    faces = []

    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("v "):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                indices = [int(p.split("/")[0]) - 1 for p in parts]
                # Triangulate if polygon
                for i in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[i], indices[i + 1]])

    verts = np.array(vertices, dtype=np.float32) if vertices else np.zeros((0, 3), dtype=np.float32)
    tris = np.array(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)

    bounds_min = verts.min(axis=0).tolist() if len(verts) > 0 else [0, 0, 0]
    bounds_max = verts.max(axis=0).tolist() if len(verts) > 0 else [0, 0, 0]

    return {
        "path": file_path,
        "format": "obj",
        "num_vertices": len(verts),
        "num_triangles": len(tris),
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


def _load_usd_info(file_path):
    """Load a USD mesh file and return info."""
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        raise RuntimeError(
            "USD/OpenUSD not installed. Install with:\n"
            "  pip install usd-core"
        )

    stage = Usd.Stage.Open(file_path)
    info = {
        "path": file_path,
        "format": "usd",
        "prims": [],
    }

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            info["prims"].append({
                "name": str(prim.GetPath()),
                "num_vertices": len(points) if points else 0,
                "num_faces": len(counts) if counts else 0,
            })

    info["num_meshes"] = len(info["prims"])
    return info
