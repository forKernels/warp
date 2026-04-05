"""E2E and subprocess tests for cli-anything-warp.

These tests invoke the real Warp library and the installed CLI command.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


def _resolve_cli(name):
    """Resolve installed CLI command; falls back to python -m for dev.

    Set env CLI_ANYTHING_FORCE_INSTALLED=1 to require the installed command.
    """
    force = os.environ.get("CLI_ANYTHING_FORCE_INSTALLED", "").strip() == "1"
    path = shutil.which(name)
    if path:
        print(f"[_resolve_cli] Using installed command: {path}")
        return [path]
    if force:
        raise RuntimeError(f"{name} not found in PATH. Install with: pip install -e .")
    module = "cli_anything.warp.warp_cli"
    print(f"[_resolve_cli] Falling back to: {sys.executable} -m {module}")
    return [sys.executable, "-m", module]


class TestRealWarpOperations(unittest.TestCase):
    """E2E tests using the real Warp library."""

    def test_device_list_real(self):
        """Verify real Warp device listing."""
        from cli_anything.warp.core.device import cmd_device_list
        result = cmd_device_list()
        self.assertEqual(result["status"], "ok")
        devices = result["data"]["devices"]
        self.assertGreaterEqual(len(devices), 1)
        # CPU must always be available
        cpu_devices = [d for d in devices if d["alias"] == "cpu"]
        self.assertEqual(len(cpu_devices), 1)
        print(f"\n  Devices found: {[d['alias'] for d in devices]}")

    def test_array_roundtrip(self):
        """Create array → save → load → verify values."""
        import numpy as np
        from cli_anything.warp.core.array import cmd_array_save, cmd_array_info

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "roundtrip.npy")

            # Save ones array
            save_result = cmd_array_save((4, 3), "float32", "cpu", "ones", path)
            self.assertEqual(save_result["status"], "ok")

            # Load and verify
            info_result = cmd_array_info(path)
            self.assertEqual(info_result["status"], "ok")
            self.assertEqual(info_result["data"]["shape"], [4, 3])

            # Verify actual values
            arr = np.load(path)
            np.testing.assert_allclose(arr, np.ones((4, 3), dtype=np.float32))
            print(f"\n  Roundtrip: {path} ({info_result['data']['file_size']} bytes)")

    def test_export_formats(self):
        """Test all export formats produce valid output."""
        from cli_anything.warp.core.export import cmd_export_array

        with tempfile.TemporaryDirectory() as tmp:
            # NPY format
            npy_path = os.path.join(tmp, "test.npy")
            result = cmd_export_array((10,), "float32", "cpu", "ones", npy_path, "npy")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(npy_path))
            # Verify NPY magic bytes
            with open(npy_path, "rb") as f:
                magic = f.read(6)
            self.assertEqual(magic[:3], b"\x93NU")  # NumPy magic
            print(f"\n  NPY: {npy_path} ({result['data']['file_size']} bytes)")

            # CSV format
            csv_path = os.path.join(tmp, "test.csv")
            result = cmd_export_array((5, 3), "float32", "cpu", "ones", csv_path, "csv")
            self.assertEqual(result["status"], "ok")
            with open(csv_path) as f:
                content = f.read()
            self.assertIn("1.0", content)
            print(f"  CSV: {csv_path} ({result['data']['file_size']} bytes)")

            # RAW format
            raw_path = os.path.join(tmp, "test.raw")
            result = cmd_export_array((10,), "float32", "cpu", "ones", raw_path, "raw")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(os.path.getsize(raw_path), 10 * 4)  # 10 float32s
            print(f"  RAW: {raw_path} ({result['data']['file_size']} bytes)")

    def test_config_roundtrip(self):
        """Show config → set value → verify change."""
        from cli_anything.warp.core.config import cmd_config_show, cmd_config_set

        # Get initial value
        show_result = cmd_config_show()
        self.assertEqual(show_result["status"], "ok")
        original_verbose = show_result["data"]["verbose"]

        # Toggle verbose
        new_value = "true" if not original_verbose else "false"
        set_result = cmd_config_set("verbose", new_value)
        self.assertEqual(set_result["status"], "ok")

        # Verify change
        show_result2 = cmd_config_show()
        expected = not original_verbose
        self.assertEqual(show_result2["data"]["verbose"], expected)

        # Restore
        cmd_config_set("verbose", str(original_verbose).lower())

    def test_mesh_obj_pipeline(self):
        """Create OBJ file → inspect with mesh info."""
        from cli_anything.warp.core.mesh import cmd_mesh_info

        with tempfile.TemporaryDirectory() as tmp:
            obj_path = os.path.join(tmp, "cube.obj")
            with open(obj_path, "w") as f:
                # Simple cube (8 vertices, 12 triangles)
                f.write("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n")
                f.write("v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n")
                f.write("f 1 2 3 4\nf 5 6 7 8\n")
                f.write("f 1 2 6 5\nf 2 3 7 6\n")
                f.write("f 3 4 8 7\nf 4 1 5 8\n")

            result = cmd_mesh_info(obj_path)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["num_vertices"], 8)
            # 6 quads → 12 triangles
            self.assertEqual(result["data"]["num_triangles"], 12)
            self.assertEqual(result["data"]["bounds_min"], [0.0, 0.0, 0.0])
            self.assertEqual(result["data"]["bounds_max"], [1.0, 1.0, 1.0])
            print(f"\n  OBJ mesh: {obj_path} (8 verts, 12 tris)")


class TestCLISubprocess(unittest.TestCase):
    """Test the installed CLI command via subprocess."""

    CLI_BASE = _resolve_cli("cli-anything-warp")

    def _run(self, args, check=True):
        return subprocess.run(
            self.CLI_BASE + args,
            capture_output=True,
            text=True,
            check=check,
            timeout=60,
        )

    def test_help(self):
        result = self._run(["--help"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("cli-anything-warp", result.stdout)
        self.assertIn("device", result.stdout)

    def test_version(self):
        result = self._run(["--version"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("1.0.0", result.stdout)

    def test_device_list_json(self):
        result = self._run(["--json", "device", "list"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertIn("devices", data["data"])

    def test_config_show_json(self):
        result = self._run(["--json", "config", "show"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertIn("version", data["data"])

    def test_array_create_json(self):
        result = self._run(["--json", "array", "create", "--shape", "5,3", "--dtype", "float32"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["data"]["shape"], [5, 3])

    def test_array_save_and_info_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = os.path.join(tmp, "sub_test.npy")

            # Save
            result = self._run([
                "--json", "array", "save",
                "--shape", "4,4", "--dtype", "float32", "--fill", "ones",
                "-o", npy_path,
            ])
            self.assertEqual(result.returncode, 0)
            self.assertTrue(os.path.exists(npy_path))

            # Info
            result = self._run(["--json", "array", "info", npy_path])
            self.assertEqual(result.returncode, 0)
            data = json.loads(self._extract_json(result.stdout))
            self.assertEqual(data["data"]["shape"], [4, 4])
            print(f"\n  Subprocess array: {npy_path} ({data['data']['file_size']} bytes)")

    def test_example_list_json(self):
        result = self._run(["--json", "example", "list"])
        self.assertEqual(result.returncode, 0)
        data = json.loads(self._extract_json(result.stdout))
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["data"]["count"], 0)

    def test_session_new_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sess.json")
            result = self._run(["--json", "session", "new", "-o", path])
            self.assertEqual(result.returncode, 0)
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                session = json.load(f)
            self.assertEqual(session["version"], "1.0.0")

    def test_export_array_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = os.path.join(tmp, "export_test.npy")
            result = self._run([
                "--json", "export", "array",
                "--shape", "10", "--dtype", "float32",
                "--fill", "ones", "-o", npy_path,
            ])
            self.assertEqual(result.returncode, 0)
            self.assertTrue(os.path.exists(npy_path))
            # Verify NPY magic bytes
            with open(npy_path, "rb") as f:
                self.assertEqual(f.read(3), b"\x93NU")
            print(f"\n  Exported: {npy_path} ({os.path.getsize(npy_path)} bytes)")

    def test_full_workflow(self):
        """Full pipeline: session → array save → array info → export."""
        with tempfile.TemporaryDirectory() as tmp:
            # Create session
            sess_path = os.path.join(tmp, "workflow.json")
            self._run(["--json", "session", "new", "-o", sess_path])
            self.assertTrue(os.path.exists(sess_path))

            # Save array
            npy_path = os.path.join(tmp, "data.npy")
            self._run([
                "--json", "array", "save",
                "--shape", "8,3", "--dtype", "float32", "--fill", "ones",
                "-o", npy_path,
            ])
            self.assertTrue(os.path.exists(npy_path))

            # Inspect array
            result = self._run(["--json", "array", "info", npy_path])
            data = json.loads(self._extract_json(result.stdout))
            self.assertEqual(data["data"]["shape"], [8, 3])
            self.assertEqual(data["data"]["size"], 24)

            # Export as CSV
            csv_path = os.path.join(tmp, "data.csv")
            self._run([
                "--json", "export", "array",
                "--shape", "8,3", "--dtype", "float32", "--fill", "ones",
                "-o", csv_path, "--format", "csv",
            ])
            self.assertTrue(os.path.exists(csv_path))
            with open(csv_path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 8)

            print(f"\n  Workflow artifacts:")
            print(f"    Session: {sess_path}")
            print(f"    NPY: {npy_path} ({os.path.getsize(npy_path)} bytes)")
            print(f"    CSV: {csv_path} ({os.path.getsize(csv_path)} bytes)")

    def _extract_json(self, stdout):
        """Extract JSON object from stdout that may contain Warp init messages."""
        # Find the JSON object in the output (starts with { and ends with })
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


if __name__ == "__main__":
    unittest.main()
