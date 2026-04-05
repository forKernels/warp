"""Export operations — saving Warp results to various formats."""

import os


def cmd_export_array(shape, dtype, device, fill, output_path, format="npy"):
    """Export a Warp array to file.

    Args:
        shape: Array dimensions.
        dtype: Data type.
        device: Device alias.
        fill: Fill value.
        output_path: Output file path.
        format: Output format ('npy', 'csv', 'raw').

    Returns:
        Dict with status and export info.
    """
    try:
        import numpy as np
        from cli_anything.warp.utils.warp_backend import get_warp

        wp = get_warp()
        dtype_map = {
            "float16": wp.float16, "float32": wp.float32, "float64": wp.float64,
            "int8": wp.int8, "int16": wp.int16, "int32": wp.int32, "int64": wp.int64,
            "uint8": wp.uint8, "uint16": wp.uint16, "uint32": wp.uint32, "uint64": wp.uint64,
        }
        wp_dtype = dtype_map.get(dtype)
        if wp_dtype is None:
            raise ValueError(f"Unknown dtype: {dtype}")

        if fill is None or fill == "zeros":
            arr = wp.zeros(shape, dtype=wp_dtype, device=device)
        elif fill == "ones":
            arr = wp.ones(shape, dtype=wp_dtype, device=device)
        else:
            arr = wp.full(shape, fill_value=float(fill), dtype=wp_dtype, device=device)

        np_arr = arr.numpy()

        if format == "npy":
            np.save(output_path, np_arr)
        elif format == "csv":
            if np_arr.ndim > 2:
                np_arr = np_arr.reshape(-1, np_arr.shape[-1])
            np.savetxt(output_path, np_arr, delimiter=",")
        elif format == "raw":
            np_arr.tofile(output_path)
        else:
            raise ValueError(f"Unknown format: {format}. Supported: npy, csv, raw")

        return {
            "status": "ok",
            "data": {
                "path": output_path,
                "format": format,
                "shape": list(arr.shape),
                "dtype": dtype,
                "file_size": os.path.getsize(output_path),
            },
            "message": f"Exported {dtype} array to {output_path} ({os.path.getsize(output_path)} bytes)",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
