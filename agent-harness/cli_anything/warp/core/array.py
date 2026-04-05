"""Array operations commands."""

import os

from cli_anything.warp.utils.warp_backend import (
    create_array,
    save_array_numpy,
)


def cmd_array_create(shape, dtype="float32", device="cpu", fill=None):
    """Create a Warp array.

    Args:
        shape: Tuple of dimensions.
        dtype: Data type string.
        device: Device alias.
        fill: Fill value.

    Returns:
        Dict with status and array info.
    """
    try:
        info = create_array(shape, dtype, device, fill)
        return {
            "status": "ok",
            "data": info,
            "message": f"Created {dtype} array with shape {info['shape']} on {info['device']}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_array_save(shape, dtype, device, fill, output_path):
    """Create an array and save it to a .npy file.

    Args:
        shape: Tuple of dimensions.
        dtype: Data type string.
        device: Device alias.
        fill: Fill value.
        output_path: Path to save .npy file.

    Returns:
        Dict with status and save info.
    """
    try:
        info = save_array_numpy(shape, dtype, device, fill, output_path)
        return {
            "status": "ok",
            "data": info,
            "message": f"Saved array to {output_path} ({info['file_size']} bytes)",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_array_info(file_path):
    """Load a .npy file and show its info.

    Args:
        file_path: Path to .npy file.

    Returns:
        Dict with status and array info.
    """
    try:
        import numpy as np
        arr = np.load(file_path)
        return {
            "status": "ok",
            "data": {
                "path": file_path,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "size": arr.size,
                "ndim": arr.ndim,
                "file_size": os.path.getsize(file_path),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
            },
            "message": f"Array: shape={list(arr.shape)}, dtype={arr.dtype}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
