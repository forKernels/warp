"""Unit tests for cli-anything-warp core modules."""

import json
import os
import tempfile
import unittest


class TestDevice(unittest.TestCase):
    """Tests for device management commands."""

    def test_device_list(self):
        from cli_anything.warp.core.device import cmd_device_list
        result = cmd_device_list()
        self.assertEqual(result["status"], "ok")
        self.assertIn("devices", result["data"])
        self.assertIsInstance(result["data"]["devices"], list)
        self.assertGreaterEqual(result["data"]["count"], 1)
        # CPU device must always be present
        aliases = [d["alias"] for d in result["data"]["devices"]]
        self.assertIn("cpu", aliases)

    def test_device_info_cpu(self):
        from cli_anything.warp.core.device import cmd_device_info
        result = cmd_device_info("cpu")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["alias"], "cpu")
        self.assertFalse(result["data"]["is_cuda"])
        self.assertTrue(result["data"]["is_cpu"])

    def test_device_info_invalid(self):
        from cli_anything.warp.core.device import cmd_device_info
        result = cmd_device_info("nonexistent:99")
        self.assertEqual(result["status"], "error")

    def test_device_set_default(self):
        from cli_anything.warp.core.device import cmd_device_set_default
        result = cmd_device_set_default("cpu")
        self.assertEqual(result["status"], "ok")


class TestArray(unittest.TestCase):
    """Tests for array commands."""

    def test_array_create_zeros(self):
        from cli_anything.warp.core.array import cmd_array_create
        result = cmd_array_create((10,), "float32", "cpu", None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["shape"], [10])
        self.assertEqual(result["data"]["dtype"], "float32")
        self.assertEqual(result["data"]["size"], 10)

    def test_array_create_ones(self):
        from cli_anything.warp.core.array import cmd_array_create
        result = cmd_array_create((5, 3), "float32", "cpu", "ones")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["shape"], [5, 3])
        self.assertEqual(result["data"]["size"], 15)

    def test_array_create_custom_dtype(self):
        from cli_anything.warp.core.array import cmd_array_create
        result = cmd_array_create((8,), "int32", "cpu", None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["dtype"], "int32")

    def test_array_save_and_info(self):
        from cli_anything.warp.core.array import cmd_array_save, cmd_array_info
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.npy")
            save_result = cmd_array_save((3, 4), "float32", "cpu", "ones", path)
            self.assertEqual(save_result["status"], "ok")
            self.assertTrue(os.path.exists(path))
            self.assertGreater(save_result["data"]["file_size"], 0)

            info_result = cmd_array_info(path)
            self.assertEqual(info_result["status"], "ok")
            self.assertEqual(info_result["data"]["shape"], [3, 4])
            self.assertAlmostEqual(info_result["data"]["min"], 1.0)
            self.assertAlmostEqual(info_result["data"]["max"], 1.0)

    def test_array_info_missing_file(self):
        from cli_anything.warp.core.array import cmd_array_info
        result = cmd_array_info("/nonexistent/path.npy")
        self.assertEqual(result["status"], "error")


class TestMesh(unittest.TestCase):
    """Tests for mesh commands."""

    def test_mesh_info_obj(self):
        from cli_anything.warp.core.mesh import cmd_mesh_info
        with tempfile.TemporaryDirectory() as tmp:
            obj_path = os.path.join(tmp, "test.obj")
            with open(obj_path, "w") as f:
                f.write("v 0.0 0.0 0.0\n")
                f.write("v 1.0 0.0 0.0\n")
                f.write("v 0.0 1.0 0.0\n")
                f.write("f 1 2 3\n")
            result = cmd_mesh_info(obj_path)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["data"]["num_vertices"], 3)
            self.assertEqual(result["data"]["num_triangles"], 1)

    def test_mesh_info_missing(self):
        from cli_anything.warp.core.mesh import cmd_mesh_info
        result = cmd_mesh_info("/nonexistent/mesh.obj")
        self.assertEqual(result["status"], "error")


class TestConfig(unittest.TestCase):
    """Tests for config commands."""

    def test_config_show(self):
        from cli_anything.warp.core.config import cmd_config_show
        result = cmd_config_show()
        self.assertEqual(result["status"], "ok")
        self.assertIn("version", result["data"])
        self.assertIn("mode", result["data"])

    def test_config_set_valid(self):
        from cli_anything.warp.core.config import cmd_config_set
        result = cmd_config_set("verbose", "false")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["key"], "verbose")

    def test_config_set_invalid(self):
        from cli_anything.warp.core.config import cmd_config_set
        result = cmd_config_set("nonexistent_key_xyz", "value")
        self.assertEqual(result["status"], "error")


class TestExample(unittest.TestCase):
    """Tests for example commands."""

    def test_example_list(self):
        from cli_anything.warp.core.example import cmd_example_list
        result = cmd_example_list()
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["data"]["count"], 0)
        self.assertIsInstance(result["data"]["categories"], list)

    def test_example_list_filter(self):
        from cli_anything.warp.core.example import cmd_example_list
        result = cmd_example_list(category="core")
        self.assertEqual(result["status"], "ok")
        for ex in result["data"]["examples"]:
            self.assertEqual(ex["category"], "core")

    def test_example_show(self):
        from cli_anything.warp.core.example import cmd_example_show
        # Find an example that exists
        from cli_anything.warp.core.example import cmd_example_list
        examples = cmd_example_list()["data"]["examples"]
        if examples:
            name = examples[0]["name"]
            result = cmd_example_show(name)
            self.assertEqual(result["status"], "ok")
            self.assertIn("source", result["data"])
            self.assertGreater(result["data"]["line_count"], 0)

    def test_example_show_missing(self):
        from cli_anything.warp.core.example import cmd_example_show
        result = cmd_example_show("nonexistent_example_xyz")
        self.assertEqual(result["status"], "error")


class TestSession(unittest.TestCase):
    """Tests for session commands."""

    def test_session_new(self):
        from cli_anything.warp.core.session import cmd_session_new
        result = cmd_session_new()
        self.assertEqual(result["status"], "ok")
        self.assertIn("version", result["data"])
        self.assertIn("default_device", result["data"])

    def test_session_save_load(self):
        from cli_anything.warp.core.session import cmd_session_new, cmd_session_save, cmd_session_load
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "session.json")
            new_result = cmd_session_new(path)
            self.assertEqual(new_result["status"], "ok")
            self.assertTrue(os.path.exists(path))

            load_result = cmd_session_load(path)
            self.assertEqual(load_result["status"], "ok")
            self.assertEqual(load_result["data"]["version"], "1.0.0")

    def test_session_load_missing(self):
        from cli_anything.warp.core.session import cmd_session_load
        result = cmd_session_load("/nonexistent/session.json")
        self.assertEqual(result["status"], "error")


class TestExport(unittest.TestCase):
    """Tests for export commands."""

    def test_export_npy(self):
        from cli_anything.warp.core.export import cmd_export_array
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.npy")
            result = cmd_export_array((10,), "float32", "cpu", "ones", path, "npy")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(path))
            self.assertGreater(result["data"]["file_size"], 0)
            print(f"\n  NPY: {path} ({result['data']['file_size']} bytes)")

    def test_export_csv(self):
        from cli_anything.warp.core.export import cmd_export_array
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.csv")
            result = cmd_export_array((5, 3), "float32", "cpu", "ones", path, "csv")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 5)
            print(f"\n  CSV: {path} ({result['data']['file_size']} bytes)")


if __name__ == "__main__":
    unittest.main()
