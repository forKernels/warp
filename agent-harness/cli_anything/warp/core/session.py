"""Session state management."""

import json
import os
import time


def _empty_session():
    return {
        "version": "1.0.0",
        "created_at": time.time(),
        "updated_at": time.time(),
        "default_device": "cpu",
        "config_overrides": {},
        "history": [],
    }


def cmd_session_new(output_path=None):
    """Create a new session.

    Args:
        output_path: Optional path to save session file.

    Returns:
        Dict with status and session data.
    """
    session = _empty_session()
    if output_path:
        with open(output_path, "w") as f:
            json.dump(session, f, indent=2)
    return {
        "status": "ok",
        "data": session,
        "message": f"New session created" + (f" at {output_path}" if output_path else ""),
    }


def cmd_session_load(file_path):
    """Load a session from file.

    Args:
        file_path: Path to session JSON file.

    Returns:
        Dict with status and session data.
    """
    try:
        with open(file_path) as f:
            session = json.load(f)
        return {
            "status": "ok",
            "data": session,
            "message": f"Session loaded from {file_path}",
        }
    except FileNotFoundError:
        return {
            "status": "error",
            "data": {},
            "message": f"Session file not found: {file_path}",
        }
    except json.JSONDecodeError as e:
        return {
            "status": "error",
            "data": {},
            "message": f"Invalid session file: {e}",
        }


def cmd_session_save(session_data, file_path):
    """Save a session to file.

    Args:
        session_data: Session dict.
        file_path: Path to save.

    Returns:
        Dict with status.
    """
    try:
        session_data["updated_at"] = time.time()
        with open(file_path, "w") as f:
            json.dump(session_data, f, indent=2)
        return {
            "status": "ok",
            "data": {"path": file_path, "file_size": os.path.getsize(file_path)},
            "message": f"Session saved to {file_path}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_session_info(session_data):
    """Show info about the current session.

    Args:
        session_data: Session dict.

    Returns:
        Dict with status and session summary.
    """
    return {
        "status": "ok",
        "data": {
            "version": session_data.get("version"),
            "created_at": session_data.get("created_at"),
            "updated_at": session_data.get("updated_at"),
            "default_device": session_data.get("default_device"),
            "config_overrides": session_data.get("config_overrides", {}),
            "history_length": len(session_data.get("history", [])),
        },
        "message": "Session info",
    }
