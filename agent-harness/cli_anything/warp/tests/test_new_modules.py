"""Tests for new core modules: kernel, module, build, benchmark, volume, sparse, interop, sim, fem, tape, render, spatial."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


def _resolve_cli(name):
    """Resolve installed CLI command."""
    force = os.environ.get("CLI_ANYTHING_FORCE_INSTALLED", "").strip() == "1"
    path = shutil.which(name)
    if path:
        return [path]
    if force:
        raise RuntimeError(f"{name} not found in PATH. Install with: pip install -e .")
    module = "cli_anything.warp.warp_cli"
    return [sys.executable, "-m", module]


# ── Kernel tests ─────────────────────────────────────────────────────

class TestKernel(unittest.TestCase):
    def test_kernel_list(self):
        from cli_anything.warp.core.kernel import cmd_kernel_list
        result = cmd_kernel_list()
        self.assertEqual(result["status"], "ok")
        self.assertIn("kernels", result["data"])
        self.assertIsInstance(result["data"]["kernels"], list)

    def test_kernel_info_missing(self):
        from cli_anything.warp.core.kernel import cmd_kernel_info
        result = cmd_kernel_info("nonexistent_kernel_xyz")
        self.assertEqual(result["status"], "error")

    def test_kernel_cache_info(self):
        from cli_anything.warp.core.kernel import cmd_kernel_cache_info
        result = cmd_kernel_cache_info()
        self.assertEqual(result["status"], "ok")
        self.assertIn("cache_dir", result["data"])

    def test_kernel_compile_missing(self):
        from cli_anything.warp.core.kernel import cmd_kernel_compile
        result = cmd_kernel_compile("/nonexistent/file.py")
        self.assertEqual(result["status"], "error")


# ── Module tests ─────────────────────────────────────────────────────

class TestModule(unittest.TestCase):
    def test_module_list(self):
        from cli_anything.warp.core.module import cmd_module_list
        result = cmd_module_list()
        self.assertEqual(result["status"], "ok")
        self.assertIn("modules", result["data"])

    def test_module_load_missing(self):
        from cli_anything.warp.core.module import cmd_module_load
        result = cmd_module_load("/nonexistent/file.py")
        self.assertEqual(result["status"], "error")

    def test_module_info_missing(self):
        from cli_anything.warp.core.module import cmd_module_info
        result = cmd_module_info("nonexistent_module_xyz")
        self.assertEqual(result["status"], "error")


# ── Build tests ──────────────────────────────────────────────────────

class TestBuild(unittest.TestCase):
    def test_build_status(self):
        from cli_anything.warp.core.build import cmd_build_status
        result = cmd_build_status()
        self.assertEqual(result["status"], "ok")
        self.assertIn("libraries", result["data"])
        self.assertIn("warp_version", result["data"])


# ── Benchmark tests ──────────────────────────────────────────────────

class TestBenchmark(unittest.TestCase):
    def test_benchmark_array(self):
        from cli_anything.warp.core.benchmark import cmd_benchmark_array
        result = cmd_benchmark_array((100,), "float32", "cpu", 10)
        self.assertEqual(result["status"], "ok")
        self.assertIn("avg_time_ms", result["data"])
        self.assertGreater(result["data"]["avg_time_ms"], 0)

    def test_benchmark_memory_cpu(self):
        from cli_anything.warp.core.benchmark import cmd_benchmark_memory
        result = cmd_benchmark_memory("cpu")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["device"], "cpu")


# ── Sparse tests ─────────────────────────────────────────────────────

class TestSparse(unittest.TestCase):
    def test_sparse_create(self):
        from cli_anything.warp.core.sparse import cmd_sparse_create
        result = cmd_sparse_create(10, 10, (1, 1), "cpu")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["nrow"], 10)
        self.assertEqual(result["data"]["ncol"], 10)

    def test_sparse_create_and_save(self):
        from cli_anything.warp.core.sparse import cmd_sparse_create, cmd_sparse_info
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "matrix.npz")
            result = cmd_sparse_create(5, 5, (1, 1), "cpu", path)
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(path))

            info = cmd_sparse_info(path)
            self.assertEqual(info["status"], "ok")
            print(f"\n  Sparse: {path} ({info['data']['file_size']} bytes)")

    def test_sparse_info_missing(self):
        from cli_anything.warp.core.sparse import cmd_sparse_info
        result = cmd_sparse_info("/nonexistent/matrix.npz")
        self.assertEqual(result["status"], "error")


# ── Interop tests ────────────────────────────────────────────────────

class TestInterop(unittest.TestCase):
    def test_interop_convert_npy_to_csv(self):
        import numpy as np
        from cli_anything.warp.core.interop import cmd_interop_convert
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = os.path.join(tmp, "data.npy")
            csv_path = os.path.join(tmp, "data.csv")
            np.save(npy_path, np.ones((5, 3), dtype=np.float32))

            result = cmd_interop_convert(npy_path, csv_path)
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(csv_path))
            self.assertEqual(result["data"]["input_format"], ".npy")
            self.assertEqual(result["data"]["output_format"], ".csv")
            print(f"\n  Converted: {npy_path} -> {csv_path}")

    def test_interop_convert_npy_to_npz(self):
        import numpy as np
        from cli_anything.warp.core.interop import cmd_interop_convert
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = os.path.join(tmp, "data.npy")
            npz_path = os.path.join(tmp, "data.npz")
            np.save(npy_path, np.zeros((10,), dtype=np.float32))

            result = cmd_interop_convert(npy_path, npz_path)
            self.assertEqual(result["status"], "ok")

    def test_interop_info_npy(self):
        import numpy as np
        from cli_anything.warp.core.interop import cmd_interop_info
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.npy")
            np.save(path, np.ones((3, 4), dtype=np.float32))

            result = cmd_interop_info(path)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["shape"], [3, 4])

    def test_interop_info_missing(self):
        from cli_anything.warp.core.interop import cmd_interop_info
        result = cmd_interop_info("/nonexistent/file.npy")
        self.assertEqual(result["status"], "error")


# ── Sim tests ────────────────────────────────────────────────────────

class TestSim(unittest.TestCase):
    def test_sim_info(self):
        from cli_anything.warp.core.sim import cmd_sim_info
        result = cmd_sim_info()
        # May be error if warp.sim not available in pip install
        self.assertIn(result["status"], ("ok", "error"))

    def test_sim_create_scene(self):
        from cli_anything.warp.core.sim import cmd_sim_create_scene
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.json")
            result = cmd_sim_create_scene(path)
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                scene = json.load(f)
            self.assertIn("bodies", scene)
            self.assertIn("gravity", scene)

    def test_sim_add_body(self):
        from cli_anything.warp.core.sim import cmd_sim_create_scene, cmd_sim_add_body
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.json")
            cmd_sim_create_scene(path)

            result = cmd_sim_add_body(path, "box", (0, 2, 0), (1, 1, 1), 1.0)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["body_count"], 1)

            result = cmd_sim_add_body(path, "sphere", (3, 1, 0), (0.5, 0.5, 0.5), 2.0)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["body_count"], 2)


# ── FEM tests ────────────────────────────────────────────────────────

class TestFem(unittest.TestCase):
    def test_fem_info(self):
        from cli_anything.warp.core.fem import cmd_fem_info
        result = cmd_fem_info()
        # May be error if warp.fem not available
        self.assertIn(result["status"], ("ok", "error"))
        if result["status"] == "ok":
            self.assertIn("geometry_types", result["data"])

    def test_fem_create_grid_2d(self):
        from cli_anything.warp.core.fem import cmd_fem_create_grid
        result = cmd_fem_create_grid("Grid2D", 8)
        if result["status"] == "ok":
            self.assertGreater(result["data"]["cell_count"], 0)
            self.assertGreater(result["data"]["vertex_count"], 0)


# ── Tape tests ───────────────────────────────────────────────────────

class TestTape(unittest.TestCase):
    def test_tape_info(self):
        from cli_anything.warp.core.tape import cmd_tape_info
        result = cmd_tape_info()
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["data"]["available"])

    def test_tape_run_missing(self):
        from cli_anything.warp.core.tape import cmd_tape_run
        result = cmd_tape_run("/nonexistent/script.py")
        self.assertEqual(result["status"], "error")


# ── Render tests ─────────────────────────────────────────────────────

class TestRender(unittest.TestCase):
    def test_render_info(self):
        from cli_anything.warp.core.render import cmd_render_info
        result = cmd_render_info()
        self.assertEqual(result["status"], "ok")
        self.assertIn("renderers", result["data"])


# ── Spatial tests ────────────────────────────────────────────────────

class TestSpatial(unittest.TestCase):
    def test_hashgrid_create(self):
        from cli_anything.warp.core.spatial import cmd_hashgrid_create
        result = cmd_hashgrid_create(64, 64, 64, "cpu")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["dim_x"], 64)

    def test_bvh_create_random(self):
        from cli_anything.warp.core.spatial import cmd_bvh_create
        result = cmd_bvh_create(num_aabbs=50, device="cpu")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["num_primitives"], 50)

    def test_bvh_create_from_mesh(self):
        from cli_anything.warp.core.spatial import cmd_bvh_create
        with tempfile.TemporaryDirectory() as tmp:
            obj_path = os.path.join(tmp, "tri.obj")
            with open(obj_path, "w") as f:
                f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n")
                f.write("f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n")
            result = cmd_bvh_create(mesh_path=obj_path, device="cpu")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["num_primitives"], 4)
            print(f"\n  BVH from mesh: {result['data']['num_primitives']} triangles")


# ── CLI Subprocess tests for new commands ────────────────────────────

class TestNewCLISubprocess(unittest.TestCase):
    CLI_BASE = _resolve_cli("cli-anything-warp")

    def _run(self, args, check=True):
        return subprocess.run(
            self.CLI_BASE + args,
            capture_output=True, text=True, check=check, timeout=60,
        )

    def _extract_json(self, stdout):
        lines = stdout.strip().split("\n")
        json_lines = []
        in_json = False
        brace_count = 0
        for line in lines:
            if not in_json and line.strip().startswith("{"):
                in_json = True
            if in_json:
                json_lines.append(line)
                brace_count += line.count("{") - line.count("}")
                if brace_count == 0:
                    break
        return "\n".join(json_lines)

    def test_kernel_cache_info_json(self):
        result = self._run(["--json", "kernel", "cache-info"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertIn("cache_dir", data["data"])

    def test_build_status_json(self):
        result = self._run(["--json", "build", "status"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertIn("libraries", data["data"])

    def test_benchmark_array_json(self):
        result = self._run(["--json", "benchmark", "array", "--shape", "100", "-n", "5"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertIn("avg_time_ms", data["data"])

    def test_benchmark_memory_json(self):
        result = self._run(["--json", "benchmark", "memory", "--device", "cpu"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")

    def test_interop_convert_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            # First create a .npy file
            npy_path = os.path.join(tmp, "data.npy")
            self._run(["--json", "array", "save", "--shape", "5,3", "-o", npy_path])
            self.assertTrue(os.path.exists(npy_path))

            # Convert to CSV
            csv_path = os.path.join(tmp, "data.csv")
            result = self._run(["--json", "interop", "convert", npy_path, csv_path])
            self.assertEqual(result.returncode, 0)
            self.assertTrue(os.path.exists(csv_path))
            print(f"\n  Interop: {npy_path} -> {csv_path}")

    def test_sparse_create_json(self):
        result = self._run(["--json", "sparse", "create", "--rows", "10", "--cols", "10"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")

    def test_spatial_hashgrid_json(self):
        result = self._run(["--json", "spatial", "hashgrid-create", "--dim", "32,32,32"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")

    def test_tape_info_json(self):
        result = self._run(["--json", "tape", "info"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")

    def test_sim_scene_workflow_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = os.path.join(tmp, "scene.json")
            # Create scene
            result = self._run(["--json", "sim", "create-scene", "-o", scene_path])
            self.assertEqual(result.returncode, 0)
            self.assertTrue(os.path.exists(scene_path))

            # Add body
            result = self._run(["--json", "sim", "add-body", scene_path, "--shape", "box"])
            self.assertEqual(result.returncode, 0)

            # Verify scene
            with open(scene_path) as f:
                scene = json.load(f)
            self.assertEqual(len(scene["bodies"]), 1)
            print(f"\n  Sim scene: {scene_path} ({len(scene['bodies'])} bodies)")


if __name__ == "__main__":
    unittest.main()
