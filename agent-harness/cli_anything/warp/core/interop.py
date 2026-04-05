"""Interop commands — convert between array formats."""

import os

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_interop_convert(input_path, output_path, output_format=None):
    """Convert an array file between formats.

    Supported conversions:
    - .npy <-> .npz
    - .npy -> .csv
    - .npy -> .raw (binary)
    - .npz -> .npy (first array)

    Args:
        input_path: Input file path.
        output_path: Output file path.
        output_format: Output format (auto-detected from extension if None).

    Returns:
        Dict with status and conversion info.
    """
    try:
        import numpy as np

        if not os.path.isfile(input_path):
            return {"status": "error", "data": {}, "message": f"File not found: {input_path}"}

        in_ext = os.path.splitext(input_path)[1].lower()
        out_ext = os.path.splitext(output_path)[1].lower()
        if output_format:
            out_ext = f".{output_format}"

        # Load input
        if in_ext == ".npy":
            arr = np.load(input_path)
        elif in_ext == ".npz":
            data = np.load(input_path)
            arr = data[data.files[0]]
        elif in_ext == ".csv":
            arr = np.loadtxt(input_path, delimiter=",")
        elif in_ext == ".raw":
            return {"status": "error", "data": {}, "message": "Cannot auto-detect dtype for .raw input. Use .npy or .npz."}
        else:
            return {"status": "error", "data": {}, "message": f"Unsupported input format: {in_ext}"}

        # Save output
        if out_ext == ".npy":
            np.save(output_path, arr)
        elif out_ext == ".npz":
            np.savez(output_path, data=arr)
        elif out_ext == ".csv":
            if arr.ndim > 2:
                arr = arr.reshape(-1, arr.shape[-1])
            np.savetxt(output_path, arr, delimiter=",")
        elif out_ext == ".raw":
            arr.tofile(output_path)
        elif out_ext == ".pt":
            try:
                import torch
                tensor = torch.from_numpy(arr)
                torch.save(tensor, output_path)
            except ImportError:
                return {"status": "error", "data": {}, "message": "PyTorch not installed. Install with: pip install torch"}
        else:
            return {"status": "error", "data": {}, "message": f"Unsupported output format: {out_ext}"}

        return {
            "status": "ok",
            "data": {
                "input": input_path,
                "output": output_path,
                "input_format": in_ext,
                "output_format": out_ext,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "input_size": os.path.getsize(input_path),
                "output_size": os.path.getsize(output_path),
            },
            "message": f"Converted {in_ext} -> {out_ext}: {output_path} ({os.path.getsize(output_path)} bytes)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_interop_info(file_path):
    """Show info about any supported array/data file.

    Args:
        file_path: Path to .npy, .npz, .csv, .pt, or .raw file.

    Returns:
        Dict with status and file info.
    """
    try:
        import numpy as np

        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        ext = os.path.splitext(file_path)[1].lower()
        info = {
            "path": file_path,
            "format": ext,
            "file_size": os.path.getsize(file_path),
        }

        if ext == ".npy":
            arr = np.load(file_path)
            info.update({
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "size": arr.size,
                "ndim": arr.ndim,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
            })
        elif ext == ".npz":
            data = np.load(file_path)
            info["arrays"] = {}
            for name in data.files:
                arr = data[name]
                info["arrays"][name] = {
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "size": arr.size,
                }
            info["array_count"] = len(data.files)
        elif ext == ".csv":
            arr = np.loadtxt(file_path, delimiter=",")
            info.update({
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "size": arr.size,
            })
        elif ext == ".pt":
            try:
                import torch
                tensor = torch.load(file_path, weights_only=True)
                info.update({
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "size": tensor.numel(),
                    "device": str(tensor.device),
                })
            except ImportError:
                info["error"] = "PyTorch not installed"
        else:
            info["note"] = f"Unknown format {ext}, showing file size only"

        return {
            "status": "ok",
            "data": info,
            "message": f"File: {file_path} ({info['file_size']} bytes)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
