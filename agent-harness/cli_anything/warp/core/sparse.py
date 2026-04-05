"""Sparse matrix operations commands."""

import os

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_sparse_create(rows, cols, block_shape=(1, 1), device="cpu", output_path=None):
    """Create a zero BSR sparse matrix.

    Args:
        rows: Number of block rows.
        cols: Number of block columns.
        block_shape: Block dimensions (rows, cols).
        device: Device alias.
        output_path: Optional path to save as .npz.

    Returns:
        Dict with status and matrix info.
    """
    try:
        wp = get_warp()
        from warp.sparse import bsr_zeros

        brow, bcol = block_shape
        if brow == 1 and bcol == 1:
            block_type = wp.float32
        elif brow == bcol:
            # Square block -> use matNN type
            mat_types = {2: wp.mat22, 3: wp.mat33, 4: wp.mat44}
            block_type = mat_types.get(brow, wp.float32)
        else:
            block_type = wp.float32

        bsr = bsr_zeros(rows, cols, block_type, device=device)

        info = {
            "nrow": bsr.nrow,
            "ncol": bsr.ncol,
            "block_shape": list(bsr.block_shape),
            "shape": list(bsr.shape),
            "nnz": bsr.nnz,
            "device": str(bsr.device),
            "scalar_type": str(bsr.scalar_type),
        }

        if output_path:
            import numpy as np
            np.savez(output_path,
                     offsets=bsr.offsets.numpy(),
                     columns=bsr.columns.numpy(),
                     values=bsr.values.numpy(),
                     shape=bsr.shape,
                     block_shape=bsr.block_shape)
            info["path"] = output_path
            info["file_size"] = os.path.getsize(output_path)

        return {
            "status": "ok",
            "data": info,
            "message": f"Created BSR matrix {bsr.shape[0]}x{bsr.shape[1]} (blocks: {rows}x{cols})",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_sparse_info(file_path):
    """Show info about a saved sparse matrix (.npz).

    Args:
        file_path: Path to .npz file.

    Returns:
        Dict with status and matrix info.
    """
    try:
        import numpy as np
        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        data = np.load(file_path)
        info = {
            "path": file_path,
            "file_size": os.path.getsize(file_path),
            "arrays": list(data.files),
        }

        if "shape" in data:
            info["shape"] = data["shape"].tolist()
        if "block_shape" in data:
            info["block_shape"] = data["block_shape"].tolist()
        if "offsets" in data:
            info["nrow"] = len(data["offsets"]) - 1
        if "columns" in data:
            info["nnz"] = len(data["columns"])
        if "values" in data:
            info["values_dtype"] = str(data["values"].dtype)
            info["values_shape"] = list(data["values"].shape)

        return {
            "status": "ok",
            "data": info,
            "message": f"Sparse matrix: shape={info.get('shape', '?')}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
