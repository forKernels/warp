"""NanoVDB volume operations commands."""

import os

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_volume_info(file_path):
    """Show info about a NanoVDB volume file.

    Args:
        file_path: Path to .nvdb file.

    Returns:
        Dict with status and volume info.
    """
    try:
        wp = get_warp()
        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        vol = wp.Volume.load_from_nvdb(file_path)
        grid_info = vol.get_grid_info()

        info = {
            "path": file_path,
            "file_size": os.path.getsize(file_path),
            "dtype": str(vol.dtype) if hasattr(vol, "dtype") else None,
            "is_index": getattr(vol, "is_index", None),
            "tile_count": vol.get_tile_count(),
            "voxel_count": vol.get_voxel_count(),
            "voxel_size": list(vol.get_voxel_size()),
        }

        # Add grid info fields
        for attr in ["grid_name", "grid_count", "transform"]:
            if hasattr(grid_info, attr):
                val = getattr(grid_info, attr)
                if val is not None:
                    info[attr] = str(val)

        return {
            "status": "ok",
            "data": info,
            "message": f"Volume: {vol.get_voxel_count()} voxels, {vol.get_tile_count()} tiles",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_volume_create(dims, voxel_size=1.0, bg_value=0.0, device="cpu", output_path=None):
    """Create a simple dense volume from a NumPy array.

    Args:
        dims: Volume dimensions (x, y, z).
        voxel_size: Voxel size in world units.
        bg_value: Background value.
        device: Device alias.
        output_path: Optional path to save as .nvdb.

    Returns:
        Dict with status and volume info.
    """
    try:
        import numpy as np
        wp = get_warp()

        # Create a simple 3D array (sphere SDF)
        nx, ny, nz = dims
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        z = np.linspace(-1, 1, nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        sdf = np.sqrt(X**2 + Y**2 + Z**2) - 0.5  # sphere radius 0.5
        sdf = sdf.astype(np.float32)

        vol = wp.Volume.load_from_numpy(
            sdf,
            min_world=(0.0, 0.0, 0.0),
            voxel_size=voxel_size,
            bg_value=bg_value,
            device=device,
        )

        info = {
            "dims": list(dims),
            "voxel_size": voxel_size,
            "bg_value": bg_value,
            "device": device,
            "tile_count": vol.get_tile_count(),
            "voxel_count": vol.get_voxel_count(),
            "content": "sphere_sdf",
        }

        if output_path:
            vol.save_to_nvdb(output_path)
            info["path"] = output_path
            info["file_size"] = os.path.getsize(output_path)

        return {
            "status": "ok",
            "data": info,
            "message": f"Created volume {nx}x{ny}x{nz}: {vol.get_voxel_count()} voxels",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
