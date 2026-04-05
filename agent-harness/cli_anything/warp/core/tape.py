"""Tape (automatic differentiation) commands."""

import os
import sys
import importlib

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_tape_info():
    """Show info about Warp's autodiff capabilities.

    Returns:
        Dict with status and autodiff info.
    """
    try:
        wp = get_warp()
        info = {
            "available": True,
            "enable_backward": wp.config.enable_backward,
            "tape_class": "wp.Tape",
            "usage": "tape = wp.Tape(); tape.backward(loss); tape.gradients",
            "supported_ops": [
                "kernel launches (forward + backward)",
                "array operations",
                "math functions (sin, cos, sqrt, ...)",
                "vector/matrix operations",
            ],
        }
        return {
            "status": "ok",
            "data": info,
            "message": f"Autodiff available (enable_backward={wp.config.enable_backward})",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_tape_run(file_path, device="cpu"):
    """Run a Python script that uses wp.Tape and report gradient info.

    The script should define a function called `run(device)` that returns
    a dict with at least a 'loss' key.

    Args:
        file_path: Path to Python script.
        device: Device alias.

    Returns:
        Dict with status and gradient info.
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

        if hasattr(py_module, "run"):
            result = py_module.run(device)
            return {
                "status": "ok",
                "data": result if isinstance(result, dict) else {"result": str(result)},
                "message": f"Tape script completed: {file_path}",
            }
        else:
            return {
                "status": "error",
                "data": {},
                "message": f"Script must define a run(device) function: {file_path}",
            }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
