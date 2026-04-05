"""Build commands — build native libraries and documentation."""

import os
import subprocess
import sys

from cli_anything.warp.utils.warp_backend import get_warp


def _find_warp_repo():
    """Find the Warp repository root (where build_lib.py lives)."""
    wp = get_warp()
    # Check if warp is installed from source (editable install)
    warp_dir = os.path.dirname(wp.__file__)
    repo_root = os.path.dirname(warp_dir)
    if os.path.isfile(os.path.join(repo_root, "build_lib.py")):
        return repo_root

    # Check common locations
    for candidate in [
        os.path.expanduser("~/_git/warp"),
        os.path.expanduser("~/warp"),
        "/home/lupin4/_git/warp",
    ]:
        if os.path.isfile(os.path.join(candidate, "build_lib.py")):
            return candidate

    return None


def cmd_build_status():
    """Check build status — whether native libraries are present.

    Returns:
        Dict with status and build info.
    """
    try:
        wp = get_warp()
        warp_dir = os.path.dirname(wp.__file__)
        bin_dir = os.path.join(warp_dir, "bin")
        repo_root = _find_warp_repo()

        libs = []
        if os.path.isdir(bin_dir):
            for f in sorted(os.listdir(bin_dir)):
                fpath = os.path.join(bin_dir, f)
                if os.path.isfile(fpath):
                    libs.append({
                        "name": f,
                        "size": os.path.getsize(fpath),
                        "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
                    })

        return {
            "status": "ok",
            "data": {
                "bin_dir": bin_dir,
                "bin_exists": os.path.isdir(bin_dir),
                "libraries": libs,
                "library_count": len(libs),
                "repo_root": repo_root,
                "repo_found": repo_root is not None,
                "warp_version": wp.config.version,
            },
            "message": f"Found {len(libs)} native libraries in {bin_dir}",
        }
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_build_lib(quick=False):
    """Build native Warp libraries.

    Args:
        quick: If True, use --quick flag (faster, requires CUDA driver >= toolkit).

    Returns:
        Dict with status and build output.
    """
    try:
        repo_root = _find_warp_repo()
        if not repo_root:
            return {
                "status": "error",
                "data": {},
                "message": "Warp repository not found. Cannot build — need build_lib.py.",
            }

        cmd = [sys.executable, os.path.join(repo_root, "build_lib.py")]
        if quick:
            cmd.append("--quick")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=600,
        )

        return {
            "status": "ok" if result.returncode == 0 else "error",
            "data": {
                "returncode": result.returncode,
                "stdout": result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout,
                "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
                "quick": quick,
            },
            "message": f"Build {'succeeded' if result.returncode == 0 else 'failed'} (code {result.returncode})",
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "data": {}, "message": "Build timed out (10 min limit)"}
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}


def cmd_build_docs():
    """Build Warp documentation.

    Returns:
        Dict with status and build output.
    """
    try:
        repo_root = _find_warp_repo()
        if not repo_root:
            return {
                "status": "error",
                "data": {},
                "message": "Warp repository not found. Cannot build docs.",
            }

        build_docs = os.path.join(repo_root, "build_docs.py")
        if not os.path.isfile(build_docs):
            return {"status": "error", "data": {}, "message": f"build_docs.py not found at {build_docs}"}

        result = subprocess.run(
            [sys.executable, build_docs],
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=300,
        )

        return {
            "status": "ok" if result.returncode == 0 else "error",
            "data": {
                "returncode": result.returncode,
                "stdout": result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout,
                "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
            },
            "message": f"Docs build {'succeeded' if result.returncode == 0 else 'failed'}",
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "data": {}, "message": "Docs build timed out (5 min limit)"}
    except Exception as e:
        return {"status": "error", "data": {}, "message": str(e)}
