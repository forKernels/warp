"""FEM (Finite Element Method) commands."""

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_fem_info():
    """Show FEM module info and available geometry types.

    Returns:
        Dict with status and FEM module info.
    """
    try:
        try:
            import warp.fem
            has_fem = True
        except ImportError:
            has_fem = False

        if not has_fem:
            return {"status": "error", "data": {}, "message": "warp.fem module not available"}

        geo_types = []
        for name in ["Grid2D", "Grid3D", "Trimesh2D", "Trimesh3D", "Tetmesh",
                      "Hexmesh", "Quadmesh2D", "Nanogrid", "AdaptiveNanogrid"]:
            if hasattr(warp.fem, name):
                geo_types.append(name)

        info = {
            "available": True,
            "geometry_types": geo_types,
            "element_bases": ["Lagrange", "Serendipity", "NonConforming"],
            "operators": ["grad", "div", "curl", "inner", "outer", "D", "normal", "position", "measure"],
        }

        return {
            "status": "ok",
            "data": info,
            "message": f"warp.fem available: {len(geo_types)} geometry types",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_fem_create_grid(grid_type="Grid2D", res=None, device="cpu"):
    """Create a FEM grid geometry.

    Args:
        grid_type: Grid type (Grid2D, Grid3D).
        res: Resolution (int or tuple). Defaults to 10 for 2D, (5,5,5) for 3D.
        device: Device alias.

    Returns:
        Dict with status and grid info.
    """
    try:
        wp = get_warp()
        import warp.fem

        if grid_type == "Grid2D":
            r = res or 10
            if isinstance(r, (list, tuple)):
                geo = warp.fem.Grid2D(res=wp.vec2i(r[0], r[1]))
            else:
                geo = warp.fem.Grid2D(res=wp.vec2i(r, r))
            info = {
                "type": "Grid2D",
                "cell_count": geo.cell_count(),
                "vertex_count": geo.vertex_count(),
                "side_count": geo.side_count(),
            }
        elif grid_type == "Grid3D":
            r = res or (5, 5, 5)
            if isinstance(r, int):
                r = (r, r, r)
            geo = warp.fem.Grid3D(res=wp.vec3i(r[0], r[1], r[2]))
            info = {
                "type": "Grid3D",
                "cell_count": geo.cell_count(),
                "vertex_count": geo.vertex_count(),
                "side_count": geo.side_count(),
            }
        else:
            return {"status": "error", "data": {}, "message": f"Unsupported grid type: {grid_type}. Use Grid2D or Grid3D."}

        info["device"] = device
        info["resolution"] = list(r) if isinstance(r, (list, tuple)) else [r, r]

        return {
            "status": "ok",
            "data": info,
            "message": f"{grid_type}: {info['cell_count']} cells, {info['vertex_count']} vertices",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
