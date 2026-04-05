"""Simulation commands — warp.sim scene management."""

import json
import os

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_sim_info():
    """Show simulation module info and capabilities.

    Returns:
        Dict with status and sim module info.
    """
    try:
        wp = get_warp()
        try:
            import warp.sim
            has_sim = True
        except ImportError:
            has_sim = False

        if not has_sim:
            return {"status": "error", "data": {}, "message": "warp.sim module not available"}

        info = {
            "available": True,
            "integrator_types": ["SemiImplicitIntegrator", "XPBDIntegrator", "FeatherstoneIntegrator", "VBDIntegrator"],
            "body_types": ["box", "sphere", "capsule", "cylinder", "cone", "mesh"],
            "joint_types": ["free", "revolute", "prismatic", "ball", "fixed", "compound", "universal", "D6"],
        }
        return {
            "status": "ok",
            "data": info,
            "message": "warp.sim available with 4 integrator types",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_sim_create_scene(output_path, gravity=-9.81, dt=1.0 / 60.0):
    """Create an empty simulation scene descriptor.

    Args:
        output_path: Path to save scene JSON.
        gravity: Gravity acceleration (m/s^2, negative = down).
        dt: Time step.

    Returns:
        Dict with status and scene info.
    """
    try:
        scene = {
            "version": "1.0",
            "gravity": [0.0, gravity, 0.0],
            "dt": dt,
            "substeps": 1,
            "bodies": [],
            "joints": [],
            "ground": True,
            "ground_plane": [0.0, 1.0, 0.0, 0.0],
        }
        with open(output_path, "w") as f:
            json.dump(scene, f, indent=2)

        return {
            "status": "ok",
            "data": {
                "path": output_path,
                "gravity": scene["gravity"],
                "dt": dt,
                "body_count": 0,
                "file_size": os.path.getsize(output_path),
            },
            "message": f"Created empty scene at {output_path}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_sim_add_body(scene_path, shape="box", pos=(0, 1, 0), size=(0.5, 0.5, 0.5), mass=1.0):
    """Add a rigid body to a scene.

    Args:
        scene_path: Path to scene JSON file.
        shape: Body shape (box, sphere, capsule).
        pos: Position (x, y, z).
        size: Size/dimensions.
        mass: Body mass.

    Returns:
        Dict with status and updated scene info.
    """
    try:
        with open(scene_path) as f:
            scene = json.load(f)

        body = {
            "id": len(scene["bodies"]),
            "shape": shape,
            "position": list(pos),
            "size": list(size),
            "mass": mass,
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "velocity": [0.0, 0.0, 0.0],
        }
        scene["bodies"].append(body)

        with open(scene_path, "w") as f:
            json.dump(scene, f, indent=2)

        return {
            "status": "ok",
            "data": {
                "body": body,
                "body_count": len(scene["bodies"]),
            },
            "message": f"Added {shape} body at {list(pos)}, total: {len(scene['bodies'])}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_sim_run(scene_path, steps=60, device="cpu", output_path=None):
    """Run a simulation from a scene descriptor.

    Args:
        scene_path: Path to scene JSON.
        steps: Number of simulation steps.
        device: Device alias.
        output_path: Optional path to save trajectory.

    Returns:
        Dict with status and simulation results.
    """
    try:
        import numpy as np
        wp = get_warp()
        import warp.sim

        with open(scene_path) as f:
            scene = json.load(f)

        builder = warp.sim.ModelBuilder()

        # Configure ground
        if scene.get("ground", True):
            gp = scene.get("ground_plane", [0.0, 1.0, 0.0, 0.0])
            builder.set_ground_plane(gp)

        # Add bodies
        for body in scene.get("bodies", []):
            b = builder.add_body(origin=wp.transform(body["position"], wp.quat_identity()))

            shape = body["shape"]
            size = body["size"]
            if shape == "box":
                builder.add_shape_box(body=b, hx=size[0], hy=size[1], hz=size[2])
            elif shape == "sphere":
                builder.add_shape_sphere(body=b, radius=size[0])
            elif shape == "capsule":
                builder.add_shape_capsule(body=b, radius=size[0], half_height=size[1])

        model = builder.finalize(device)
        model.gravity = scene.get("gravity", [0.0, -9.81, 0.0])

        integrator = warp.sim.SemiImplicitIntegrator()
        dt = scene.get("dt", 1.0 / 60.0)

        state_0 = model.state()
        state_1 = model.state()

        trajectory = []

        for step in range(steps):
            state_0.clear_forces()
            integrator.simulate(model, state_0, state_1, dt)
            # Record positions
            if model.body_count > 0:
                pos = state_1.body_q.numpy()
                trajectory.append(pos.tolist())
            state_0, state_1 = state_1, state_0

        result_data = {
            "scene": scene_path,
            "steps": steps,
            "dt": dt,
            "device": device,
            "body_count": model.body_count,
        }

        if trajectory:
            result_data["final_positions"] = trajectory[-1] if trajectory else []

        if output_path and trajectory:
            np.save(output_path, np.array(trajectory))
            result_data["trajectory_path"] = output_path
            result_data["trajectory_size"] = os.path.getsize(output_path)

        return {
            "status": "ok",
            "data": result_data,
            "message": f"Simulated {steps} steps ({model.body_count} bodies, dt={dt})",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
