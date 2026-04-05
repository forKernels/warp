"""Render commands — USD scene creation and export."""

import os

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_render_info():
    """Show rendering module info and available renderers.

    Returns:
        Dict with status and renderer info.
    """
    try:
        renderers = []
        try:
            from warp.render import UsdRenderer
            renderers.append({
                "name": "UsdRenderer",
                "type": "offline",
                "formats": ["usd", "usda", "usdc"],
            })
        except ImportError:
            pass

        try:
            from warp.render import OpenGLRenderer
            renderers.append({
                "name": "OpenGLRenderer",
                "type": "realtime",
                "note": "Requires display (not headless)",
            })
        except ImportError:
            pass

        has_usd = any(r["name"] == "UsdRenderer" for r in renderers)

        return {
            "status": "ok",
            "data": {
                "renderers": renderers,
                "renderer_count": len(renderers),
                "has_usd": has_usd,
                "usd_install": "pip install usd-core" if not has_usd else None,
            },
            "message": f"Found {len(renderers)} renderer(s)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_render_usd_create(output_path, up_axis="Y", fps=60):
    """Create a USD stage with basic setup.

    Args:
        output_path: Path to save USD file (.usd, .usda, .usdc).
        up_axis: Up axis ("X", "Y", or "Z").
        fps: Frames per second.

    Returns:
        Dict with status and stage info.
    """
    try:
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            return {"status": "error", "data": {}, "message": "USD not installed. Install with: pip install usd-core"}

        stage = Usd.Stage.CreateNew(output_path)
        UsdGeom.SetStageUpAxis(stage, up_axis)
        stage.SetTimeCodesPerSecond(fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(fps)  # 1 second default

        # Add root xform
        root = UsdGeom.Xform.Define(stage, "/root")

        stage.Save()

        return {
            "status": "ok",
            "data": {
                "path": output_path,
                "up_axis": up_axis,
                "fps": fps,
                "file_size": os.path.getsize(output_path),
            },
            "message": f"Created USD stage at {output_path}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_render_usd_add_mesh(stage_path, mesh_path, prim_path="/root/mesh"):
    """Add a mesh to an existing USD stage.

    Args:
        stage_path: Path to USD stage file.
        mesh_path: Path to OBJ mesh file.
        prim_path: USD prim path for the mesh.

    Returns:
        Dict with status and mesh info.
    """
    try:
        try:
            from pxr import Usd, UsdGeom, Vt, Gf
        except ImportError:
            return {"status": "error", "data": {}, "message": "USD not installed. Install with: pip install usd-core"}

        if not os.path.isfile(stage_path):
            return {"status": "error", "data": {}, "message": f"Stage not found: {stage_path}"}
        if not os.path.isfile(mesh_path):
            return {"status": "error", "data": {}, "message": f"Mesh not found: {mesh_path}"}

        # Parse OBJ
        vertices = []
        faces = []
        face_counts = []
        with open(mesh_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("v "):
                    parts = line.split()
                    vertices.append(Gf.Vec3f(float(parts[1]), float(parts[2]), float(parts[3])))
                elif line.startswith("f "):
                    parts = line.split()[1:]
                    indices = [int(p.split("/")[0]) - 1 for p in parts]
                    face_counts.append(len(indices))
                    faces.extend(indices)

        stage = Usd.Stage.Open(stage_path)
        mesh_prim = UsdGeom.Mesh.Define(stage, prim_path)
        mesh_prim.GetPointsAttr().Set(Vt.Vec3fArray(vertices))
        mesh_prim.GetFaceVertexIndicesAttr().Set(Vt.IntArray(faces))
        mesh_prim.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))

        stage.Save()

        return {
            "status": "ok",
            "data": {
                "stage": stage_path,
                "mesh": mesh_path,
                "prim_path": prim_path,
                "vertex_count": len(vertices),
                "face_count": len(face_counts),
                "file_size": os.path.getsize(stage_path),
            },
            "message": f"Added mesh ({len(vertices)} verts, {len(face_counts)} faces) to {stage_path}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_render_usd_info(file_path):
    """Show info about a USD file.

    Args:
        file_path: Path to USD file.

    Returns:
        Dict with status and stage info.
    """
    try:
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            return {"status": "error", "data": {}, "message": "USD not installed. Install with: pip install usd-core"}

        if not os.path.isfile(file_path):
            return {"status": "error", "data": {}, "message": f"File not found: {file_path}"}

        stage = Usd.Stage.Open(file_path)
        up_axis = UsdGeom.GetStageUpAxis(stage)
        fps = stage.GetTimeCodesPerSecond()

        prims = []
        for prim in stage.Traverse():
            prim_info = {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
            }
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                prim_info["vertices"] = len(points) if points else 0
                prim_info["faces"] = len(counts) if counts else 0
            prims.append(prim_info)

        return {
            "status": "ok",
            "data": {
                "path": file_path,
                "file_size": os.path.getsize(file_path),
                "up_axis": up_axis,
                "fps": fps,
                "prims": prims,
                "prim_count": len(prims),
            },
            "message": f"USD stage: {len(prims)} prims, up={up_axis}, fps={fps}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
