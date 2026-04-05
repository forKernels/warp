"""Configuration management commands."""

from cli_anything.warp.utils.warp_backend import get_warp, get_warp_config


def cmd_config_show():
    """Show current Warp configuration.

    Returns:
        Dict with status and configuration.
    """
    try:
        cfg = get_warp_config()
        return {
            "status": "ok",
            "data": cfg,
            "message": f"Warp v{cfg['version']} ({cfg['mode']} mode)",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_config_set(key, value):
    """Set a Warp configuration value.

    Args:
        key: Config key name.
        value: Value to set.

    Returns:
        Dict with status.
    """
    try:
        wp = get_warp()
        cfg = wp.config

        if not hasattr(cfg, key):
            return {
                "status": "error",
                "data": {"available_keys": sorted(k for k in dir(cfg) if not k.startswith("_"))},
                "message": f"Unknown config key: {key}",
            }

        old_value = getattr(cfg, key)
        # Type coercion based on current value type
        if isinstance(old_value, bool):
            value = value.lower() in ("true", "1", "yes")
        elif isinstance(old_value, int):
            value = int(value)
        elif isinstance(old_value, float):
            value = float(value)

        setattr(cfg, key, value)
        return {
            "status": "ok",
            "data": {"key": key, "old_value": str(old_value), "new_value": str(value)},
            "message": f"Set {key} = {value} (was {old_value})",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
