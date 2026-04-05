"""Module loading and inspection commands."""

import importlib
import os
import sys

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_module_list():
    """List all loaded Warp modules.

    Returns:
        Dict with status and module list.
    """
    try:
        wp = get_warp()
        modules = []
        for name, mod in wp.context.user_modules.items():
            modules.append({
                "name": name,
                "kernel_count": len(mod.kernels),
                "function_count": len(mod.functions),
                "struct_count": len(getattr(mod, "structs", {})),
            })
        return {
            "status": "ok",
            "data": {"modules": modules, "count": len(modules)},
            "message": f"Found {len(modules)} loaded module(s)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_module_load(file_path):
    """Load a Python file as a Warp module.

    Args:
        file_path: Path to Python file with @wp.kernel/@wp.func definitions.

    Returns:
        Dict with status and loaded module info.
    """
    try:
        wp = get_warp()
        file_path = os.path.abspath(file_path)
        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        module_name = os.path.splitext(os.path.basename(file_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        py_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = py_module
        spec.loader.exec_module(py_module)

        # Collect what was loaded
        kernels = []
        functions = []
        structs = []
        for mod_name, mod in wp.context.user_modules.items():
            if module_name in mod_name:
                kernels.extend(list(mod.kernels.keys()))
                functions.extend(list(mod.functions.keys()))
                structs.extend(list(getattr(mod, "structs", {}).keys()))

        return {
            "status": "ok",
            "data": {
                "file": file_path,
                "module_name": module_name,
                "kernels": kernels,
                "functions": functions,
                "structs": structs,
                "kernel_count": len(kernels),
                "function_count": len(functions),
                "struct_count": len(structs),
            },
            "message": f"Loaded {module_name}: {len(kernels)} kernels, {len(functions)} functions",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_module_info(name):
    """Get detailed info about a loaded module.

    Args:
        name: Module name.

    Returns:
        Dict with status and module details.
    """
    try:
        wp = get_warp()
        for mod_name, mod in wp.context.user_modules.items():
            if mod_name == name or name in mod_name:
                kernels = []
                for k_name, k in mod.kernels.items():
                    kernels.append({
                        "name": k_name,
                        "is_generic": getattr(k, "is_generic", False),
                    })
                functions = []
                for f_name, f in mod.functions.items():
                    functions.append({
                        "name": f_name,
                        "return_type": str(getattr(f, "value_type", None)),
                    })
                structs = list(getattr(mod, "structs", {}).keys())
                options = {}
                if hasattr(mod, "options"):
                    for attr in ["max_unroll", "enable_backward", "fast_math", "mode"]:
                        if hasattr(mod.options, attr):
                            options[attr] = getattr(mod.options, attr)

                return {
                    "status": "ok",
                    "data": {
                        "name": mod_name,
                        "kernels": kernels,
                        "functions": functions,
                        "structs": structs,
                        "options": options,
                        "dependency_count": len(getattr(mod, "references", set())),
                    },
                    "message": f"Module {mod_name}: {len(kernels)} kernels, {len(functions)} functions",
                }
        return {"status": "error", "data": {}, "message": f"Module not found: {name}"}
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
