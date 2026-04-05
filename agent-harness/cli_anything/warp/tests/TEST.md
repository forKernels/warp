# TEST.md — cli-anything-warp Test Plan & Results

## Test Inventory Plan

- `test_core.py`: ~20 unit tests planned
- `test_full_e2e.py`: ~15 E2E + subprocess tests planned

## Unit Test Plan (`test_core.py`)

### device.py
- `test_device_list` — returns OK status with device list
- `test_device_info_cpu` — returns CPU device info
- `test_device_info_invalid` — returns error for non-existent device
- `test_device_set_default` — sets default device

### array.py
- `test_array_create_zeros` — creates zero-filled array
- `test_array_create_ones` — creates ones-filled array
- `test_array_create_custom_dtype` — creates array with int32
- `test_array_save_load` — save .npy and verify with array info
- `test_array_info_missing_file` — error for missing file

### mesh.py
- `test_mesh_info_obj` — loads and inspects an OBJ mesh file
- `test_mesh_info_missing` — error for missing file

### config.py
- `test_config_show` — returns config dict
- `test_config_set_valid` — sets a valid config key
- `test_config_set_invalid` — error for unknown key

### example.py
- `test_example_list` — lists examples with categories
- `test_example_list_filter` — filters by category
- `test_example_show` — shows example source code
- `test_example_show_missing` — error for unknown example

### session.py
- `test_session_new` — creates empty session
- `test_session_save_load` — round-trip save/load
- `test_session_load_missing` — error for missing file

### export.py
- `test_export_npy` — exports array to .npy format
- `test_export_csv` — exports array to CSV format

## E2E Test Plan (`test_full_e2e.py`)

### Real Warp Operations
- `test_device_list_real` — calls actual Warp device listing
- `test_array_create_gpu` — creates array on GPU (if available)
- `test_array_roundtrip` — create → save → load → verify values
- `test_export_formats` — test npy, csv, raw export formats

### CLI Subprocess Tests (TestCLISubprocess)
- `test_help` — `--help` returns 0
- `test_version` — `--version` works
- `test_device_list_json` — `--json device list` returns valid JSON
- `test_config_show_json` — `--json config show` returns valid JSON
- `test_array_create_json` — `--json array create` returns valid JSON
- `test_array_save_json` — saves real .npy file via subprocess
- `test_array_info_json` — reads saved .npy via subprocess
- `test_example_list_json` — lists examples via subprocess
- `test_session_new_json` — creates session via subprocess
- `test_full_workflow` — full create → save → info pipeline via subprocess

## Realistic Workflow Scenarios

1. **Device discovery pipeline**: List devices → pick best → set default → verify
2. **Array I/O pipeline**: Create array → save to .npy → load and inspect → export to CSV
3. **Config management**: Show config → modify mode → verify change
4. **Example exploration**: List categories → filter → show source

---

## Test Results (v2 — full suite)

```
======================== 75 passed in 12.75s ========================

test_core.py (23 tests):
  TestDevice: test_device_info_cpu, test_device_info_invalid, test_device_list, test_device_set_default
  TestArray: test_array_create_custom_dtype, test_array_create_ones, test_array_create_zeros, test_array_info_missing_file, test_array_save_and_info
  TestMesh: test_mesh_info_missing, test_mesh_info_obj
  TestConfig: test_config_set_invalid, test_config_set_valid, test_config_show
  TestExample: test_example_list, test_example_list_filter, test_example_show, test_example_show_missing
  TestSession: test_session_load_missing, test_session_new, test_session_save_load
  TestExport: test_export_csv, test_export_npy

test_full_e2e.py (15 tests):
  TestRealWarpOperations: test_array_roundtrip, test_config_roundtrip, test_device_list_real, test_export_formats, test_mesh_obj_pipeline
  TestCLISubprocess: test_array_create_json, test_array_save_and_info_json, test_config_show_json, test_device_list_json, test_example_list_json, test_export_array_json, test_full_workflow, test_help, test_session_new_json, test_version

test_new_modules.py (37 tests):
  TestKernel: test_kernel_cache_info, test_kernel_compile_missing, test_kernel_info_missing, test_kernel_list
  TestModule: test_module_info_missing, test_module_list, test_module_load_missing
  TestBuild: test_build_status
  TestBenchmark: test_benchmark_array, test_benchmark_memory_cpu
  TestSparse: test_sparse_create, test_sparse_create_and_save, test_sparse_info_missing
  TestInterop: test_interop_convert_npy_to_csv, test_interop_convert_npy_to_npz, test_interop_info_missing, test_interop_info_npy
  TestSim: test_sim_add_body, test_sim_create_scene, test_sim_info
  TestFem: test_fem_create_grid_2d, test_fem_info
  TestTape: test_tape_info, test_tape_run_missing
  TestRender: test_render_info
  TestSpatial: test_bvh_create_from_mesh, test_bvh_create_random, test_hashgrid_create
  TestNewCLISubprocess: test_benchmark_array_json, test_benchmark_memory_json, test_build_status_json, test_interop_convert_json, test_kernel_cache_info_json, test_sim_scene_workflow_json, test_sparse_create_json, test_spatial_hashgrid_json, test_tape_info_json
```

### Summary

- **Total tests**: 75
- **Passed**: 75 (100%)
- **Failed**: 0
- **Execution time**: 12.75s
- **Test files**: 3 (test_core.py: 23, test_full_e2e.py: 15, test_new_modules.py: 37)
- **Subprocess tests**: 19 total (10 original + 9 new)

### Coverage

All 18 command groups tested:
device, kernel, module, array, mesh, volume (implicit), sparse, config, example, export, interop, benchmark, build, sim, fem, tape, render, spatial

Coverage includes: happy paths, error paths (missing files, invalid inputs), real Warp library operations, subprocess CLI invocation, output format verification, and multi-step workflow tests.
