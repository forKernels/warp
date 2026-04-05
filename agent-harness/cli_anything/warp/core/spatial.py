"""Spatial data structure commands — HashGrid and BVH."""

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_hashgrid_create(dim_x=128, dim_y=128, dim_z=128, device="cpu"):
    """Create a hash grid for spatial queries.

    Args:
        dim_x: Grid dimension X.
        dim_y: Grid dimension Y.
        dim_z: Grid dimension Z.
        device: Device alias.

    Returns:
        Dict with status and hash grid info.
    """
    try:
        wp = get_warp()
        grid = wp.HashGrid(dim_x, dim_y, dim_z, device=device)

        return {
            "status": "ok",
            "data": {
                "dim_x": dim_x,
                "dim_y": dim_y,
                "dim_z": dim_z,
                "device": str(grid.device),
                "id": grid.id,
            },
            "message": f"HashGrid created: {dim_x}x{dim_y}x{dim_z} on {device}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_hashgrid_build(dim_x=128, dim_y=128, dim_z=128, num_points=1000, radius=0.1, device="cpu"):
    """Create a hash grid and build it with random points.

    Args:
        dim_x: Grid dimension X.
        dim_y: Grid dimension Y.
        dim_z: Grid dimension Z.
        num_points: Number of random points.
        radius: Cell radius.
        device: Device alias.

    Returns:
        Dict with status and grid info.
    """
    try:
        import numpy as np
        wp = get_warp()

        points_np = np.random.rand(num_points, 3).astype(np.float32) * float(dim_x)
        points = wp.array(points_np, dtype=wp.vec3, device=device)

        grid = wp.HashGrid(dim_x, dim_y, dim_z, device=device)
        grid.build(points, radius)

        return {
            "status": "ok",
            "data": {
                "dim_x": dim_x,
                "dim_y": dim_y,
                "dim_z": dim_z,
                "num_points": num_points,
                "radius": radius,
                "device": str(grid.device),
            },
            "message": f"HashGrid built: {dim_x}x{dim_y}x{dim_z}, {num_points} points, radius={radius}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_bvh_create(mesh_path=None, num_aabbs=None, device="cpu"):
    """Create a BVH (Bounding Volume Hierarchy).

    Either from a mesh file or from random AABBs.

    Args:
        mesh_path: Path to OBJ mesh file (optional).
        num_aabbs: Number of random AABBs (if no mesh).
        device: Device alias.

    Returns:
        Dict with status and BVH info.
    """
    try:
        import numpy as np
        wp = get_warp()

        if mesh_path:
            # Load OBJ and create AABBs from triangles
            import os
            if not os.path.isfile(mesh_path):
                return {"status": "error", "data": {}, "message": f"File not found: {mesh_path}"}

            vertices = []
            faces = []
            with open(mesh_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("v "):
                        parts = line.split()
                        vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    elif line.startswith("f "):
                        parts = line.split()[1:]
                        indices = [int(p.split("/")[0]) - 1 for p in parts]
                        for i in range(1, len(indices) - 1):
                            faces.append([indices[0], indices[i], indices[i + 1]])

            verts = np.array(vertices, dtype=np.float32)
            tris = np.array(faces, dtype=np.int32)

            lowers = []
            uppers = []
            for tri in tris:
                tri_verts = verts[tri]
                lowers.append(tri_verts.min(axis=0))
                uppers.append(tri_verts.max(axis=0))

            lowers = np.array(lowers, dtype=np.float32)
            uppers = np.array(uppers, dtype=np.float32)
            source = f"mesh:{mesh_path}"
        else:
            n = num_aabbs or 100
            lowers = np.random.rand(n, 3).astype(np.float32) * 10.0
            uppers = lowers + np.random.rand(n, 3).astype(np.float32) * 0.5
            source = f"random:{n}"

        lowers_wp = wp.array(lowers, dtype=wp.vec3, device=device)
        uppers_wp = wp.array(uppers, dtype=wp.vec3, device=device)

        bvh = wp.Bvh(lowers_wp, uppers_wp)

        return {
            "status": "ok",
            "data": {
                "source": source,
                "num_primitives": len(lowers),
                "device": str(bvh.device),
                "bounds_min": lowers.min(axis=0).tolist(),
                "bounds_max": uppers.max(axis=0).tolist(),
            },
            "message": f"BVH created: {len(lowers)} primitives on {device}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
