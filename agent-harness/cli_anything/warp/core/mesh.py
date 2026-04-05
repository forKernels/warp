"""Mesh operations commands."""

from cli_anything.warp.utils.warp_backend import load_mesh_info


def cmd_mesh_info(file_path):
    """Load a mesh file and show info.

    Args:
        file_path: Path to mesh file (.obj, .usd).

    Returns:
        Dict with status and mesh info.
    """
    try:
        info = load_mesh_info(file_path)
        return {
            "status": "ok",
            "data": info,
            "message": f"Mesh: {info.get('num_vertices', '?')} vertices, {info.get('num_triangles', '?')} triangles",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
