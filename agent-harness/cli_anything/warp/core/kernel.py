"""Kernel inspection and cache management commands."""

import os
import importlib
import sys

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_kernel_list():
    """List all loaded kernels across all modules.

    Returns:
        Dict with status and kernel list.
    """
    try:
        wp = get_warp()
        kernels = []
        # Iterate through all registered modules
        for mod_name, mod in list(wp.context.user_modules.items()):
            for k_name, k in mod.kernels.items():
                kernels.append({
                    "name": k_name,
                    "module": mod_name,
                    "is_generic": getattr(k, "is_generic", False),
                    "overload_count": len(getattr(k, "overloads", {})),
                })
        return {
            "status": "ok",
            "data": {"kernels": kernels, "count": len(kernels)},
            "message": f"Found {len(kernels)} loaded kernel(s)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_kernel_info(name):
    """Get detailed info about a specific kernel.

    Args:
        name: Kernel name or key.

    Returns:
        Dict with status and kernel details.
    """
    try:
        wp = get_warp()
        for mod_name, mod in wp.context.user_modules.items():
            for k_name, k in mod.kernels.items():
                if k_name == name or k_name.endswith(f".{name}"):
                    func = k.func
                    import inspect
                    sig = inspect.signature(func)
                    params = []
                    for pname, param in sig.parameters.items():
                        annotation = param.annotation if param.annotation != inspect.Parameter.empty else "Any"
                        params.append({
                            "name": pname,
                            "type": str(annotation),
                        })
                    source_file = inspect.getfile(func)
                    source_line = inspect.getsourcelines(func)[1]
                    return {
                        "status": "ok",
                        "data": {
                            "name": k_name,
                            "module": mod_name,
                            "params": params,
                            "is_generic": getattr(k, "is_generic", False),
                            "source_file": source_file,
                            "source_line": source_line,
                            "overload_count": len(getattr(k, "overloads", {})),
                        },
                        "message": f"Kernel: {k_name} ({len(params)} params)",
                    }
        return {"status": "error", "data": {}, "message": f"Kernel not found: {name}"}
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_kernel_compile(file_path):
    """Compile all kernels in a Python file.

    Args:
        file_path: Path to a Python file containing @wp.kernel functions.

    Returns:
        Dict with status and compiled kernel info.
    """
    try:
        wp = get_warp()
        file_path = os.path.abspath(file_path)
        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        # Load the module
        module_name = os.path.splitext(os.path.basename(file_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        py_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = py_module
        spec.loader.exec_module(py_module)

        # Find kernels that were loaded
        compiled = []
        for mod_name, mod in wp.context.user_modules.items():
            if module_name in mod_name:
                for k_name, k in mod.kernels.items():
                    compiled.append({"name": k_name, "module": mod_name})

        return {
            "status": "ok",
            "data": {"file": file_path, "kernels": compiled, "count": len(compiled)},
            "message": f"Compiled {len(compiled)} kernel(s) from {file_path}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_kernel_cache_info():
    """Show kernel cache information.

    Returns:
        Dict with status and cache details.
    """
    try:
        wp = get_warp()
        cache_dir = wp.config.kernel_cache_dir
        if not cache_dir or not os.path.isdir(cache_dir):
            return {
                "status": "ok",
                "data": {"cache_dir": cache_dir, "exists": False, "file_count": 0, "total_size": 0},
                "message": f"Cache dir: {cache_dir} (does not exist)",
            }

        total_size = 0
        file_count = 0
        extensions = {}
        for root, dirs, files in os.walk(cache_dir):
            for f in files:
                fpath = os.path.join(root, f)
                fsize = os.path.getsize(fpath)
                total_size += fsize
                file_count += 1
                ext = os.path.splitext(f)[1]
                extensions[ext] = extensions.get(ext, 0) + 1

        return {
            "status": "ok",
            "data": {
                "cache_dir": cache_dir,
                "exists": True,
                "file_count": file_count,
                "total_size": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "file_types": extensions,
            },
            "message": f"Cache: {file_count} files, {total_size / (1024*1024):.1f} MB at {cache_dir}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_kernel_cache_clear():
    """Clear the kernel cache.

    Returns:
        Dict with status.
    """
    try:
        wp = get_warp()
        cache_dir = wp.config.kernel_cache_dir
        if not cache_dir or not os.path.isdir(cache_dir):
            return {"status": "ok", "data": {}, "message": "No cache to clear"}

        import shutil
        file_count = sum(len(files) for _, _, files in os.walk(cache_dir))
        shutil.rmtree(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)

        return {
            "status": "ok",
            "data": {"cache_dir": cache_dir, "files_removed": file_count},
            "message": f"Cleared {file_count} files from {cache_dir}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
