"""Benchmarking commands — time Warp operations."""

import time

from cli_anything.warp.utils.warp_backend import get_warp


def cmd_benchmark_array(shape, dtype="float32", device="cpu", iterations=100):
    """Benchmark array creation.

    Args:
        shape: Array dimensions.
        dtype: Data type string.
        device: Device alias.
        iterations: Number of iterations.

    Returns:
        Dict with status and timing results.
    """
    try:
        wp = get_warp()
        dtype_map = {
            "float16": wp.float16, "float32": wp.float32, "float64": wp.float64,
            "int32": wp.int32, "int64": wp.int64,
        }
        wp_dtype = dtype_map.get(dtype, wp.float32)

        # Warmup
        for _ in range(5):
            wp.zeros(shape, dtype=wp_dtype, device=device)
        if device.startswith("cuda"):
            wp.synchronize_device(device)

        # Benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            wp.zeros(shape, dtype=wp_dtype, device=device)
        if device.startswith("cuda"):
            wp.synchronize_device(device)
        elapsed = time.perf_counter() - start

        import numpy as np
        element_count = int(np.prod(shape))
        bytes_per = element_count * wp.types.type_size_in_bytes(wp_dtype)

        return {
            "status": "ok",
            "data": {
                "operation": "array_create",
                "shape": list(shape),
                "dtype": dtype,
                "device": device,
                "iterations": iterations,
                "total_time_s": round(elapsed, 6),
                "avg_time_ms": round(elapsed / iterations * 1000, 4),
                "throughput_gb_s": round(bytes_per * iterations / elapsed / 1e9, 3),
            },
            "message": f"Array create: {elapsed/iterations*1000:.3f} ms/iter ({iterations} iters)",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_benchmark_copy(shape, dtype="float32", src_device="cpu", dst_device="cuda:0", iterations=100):
    """Benchmark device-to-device array copy.

    Args:
        shape: Array dimensions.
        dtype: Data type string.
        src_device: Source device.
        dst_device: Destination device.
        iterations: Number of iterations.

    Returns:
        Dict with status and timing results.
    """
    try:
        wp = get_warp()
        dtype_map = {
            "float16": wp.float16, "float32": wp.float32, "float64": wp.float64,
            "int32": wp.int32, "int64": wp.int64,
        }
        wp_dtype = dtype_map.get(dtype, wp.float32)

        src = wp.zeros(shape, dtype=wp_dtype, device=src_device)

        # Warmup
        for _ in range(5):
            wp.clone(src, device=dst_device)
        wp.synchronize()

        # Benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            wp.clone(src, device=dst_device)
        wp.synchronize()
        elapsed = time.perf_counter() - start

        import numpy as np
        element_count = int(np.prod(shape))
        bytes_per = element_count * wp.types.type_size_in_bytes(wp_dtype)

        return {
            "status": "ok",
            "data": {
                "operation": "copy",
                "shape": list(shape),
                "dtype": dtype,
                "src_device": src_device,
                "dst_device": dst_device,
                "iterations": iterations,
                "total_time_s": round(elapsed, 6),
                "avg_time_ms": round(elapsed / iterations * 1000, 4),
                "throughput_gb_s": round(bytes_per * iterations / elapsed / 1e9, 3),
            },
            "message": f"Copy {src_device}->{dst_device}: {elapsed/iterations*1000:.3f} ms/iter",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_benchmark_memory(device="cuda:0"):
    """Show memory usage on a device.

    Args:
        device: Device alias.

    Returns:
        Dict with status and memory info.
    """
    try:
        wp = get_warp()
        d = wp.get_device(device)

        info = {"device": device, "alias": d.alias}

        if d.is_cuda:
            meminfo = d.context_guard.__enter__() if hasattr(d, "context_guard") else None
            try:
                import ctypes
                free = ctypes.c_size_t()
                total = ctypes.c_size_t()
                # Use CUDA runtime to query memory
                try:
                    total_mem = getattr(d, "total_memory", None)
                    if total_mem:
                        info["total_memory"] = total_mem
                        info["total_memory_gb"] = round(total_mem / (1024**3), 2)
                except Exception:
                    pass

                # Try to get allocator stats
                try:
                    alloc = wp.get_device(device).allocator
                    if hasattr(alloc, "pool_size"):
                        info["pool_size"] = alloc.pool_size
                        info["pool_size_mb"] = round(alloc.pool_size / (1024**2), 2)
                except Exception:
                    pass

            finally:
                if meminfo is not None:
                    d.context_guard.__exit__(None, None, None)
        else:
            import os
            try:
                mem_info = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                info["total_memory"] = mem_info
                info["total_memory_gb"] = round(mem_info / (1024**3), 2)
            except (ValueError, OSError):
                pass

        return {
            "status": "ok",
            "data": info,
            "message": f"Memory info for {device}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
