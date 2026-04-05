"""Device management commands."""

from cli_anything.warp.utils.warp_backend import (
    get_warp,
    list_devices,
    get_device_info,
)


def cmd_device_list():
    """List all available Warp devices.

    Returns:
        Dict with status and device list.
    """
    devices = list_devices()
    return {
        "status": "ok",
        "data": {"devices": devices, "count": len(devices)},
        "message": f"Found {len(devices)} device(s)",
    }


def cmd_device_info(device_name):
    """Get info about a specific device.

    Args:
        device_name: Device alias (e.g. 'cpu', 'cuda:0').

    Returns:
        Dict with status and device info.
    """
    try:
        info = get_device_info(device_name)
        return {
            "status": "ok",
            "data": info,
            "message": f"Device: {info['name']}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_device_set_default(device_name):
    """Set the default Warp device.

    Args:
        device_name: Device alias to set as default.

    Returns:
        Dict with status.
    """
    try:
        wp = get_warp()
        wp.set_device(device_name)
        return {
            "status": "ok",
            "data": {"default_device": device_name},
            "message": f"Default device set to {device_name}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
