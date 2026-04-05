"""Example management commands."""

from cli_anything.warp.utils.warp_backend import list_examples, run_example


def cmd_example_list(category=None):
    """List available Warp examples.

    Args:
        category: Optional category filter.

    Returns:
        Dict with status and examples list.
    """
    try:
        examples = list_examples()
        if category:
            examples = [e for e in examples if e["category"] == category]

        categories = sorted(set(e["category"] for e in examples))
        return {
            "status": "ok",
            "data": {
                "examples": examples,
                "count": len(examples),
                "categories": categories,
            },
            "message": f"Found {len(examples)} example(s) in {len(categories)} categories",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_example_run(name):
    """Run a Warp example.

    Args:
        name: Example name (e.g. 'example_sph') or full module path.

    Returns:
        Dict with status and run result.
    """
    try:
        # If it's already a full module path, use it
        if name.startswith("warp.examples."):
            module_name = name
        else:
            # Search for the example
            examples = list_examples()
            matches = [e for e in examples if e["name"] == name]
            if not matches:
                # Try partial match
                matches = [e for e in examples if name in e["name"]]
            if not matches:
                return {
                    "status": "error",
                    "data": {},
                    "message": f"Example not found: {name}",
                }
            module_name = matches[0]["module"]

        result = run_example(module_name)
        status = "ok" if result["returncode"] == 0 else "error"
        return {
            "status": status,
            "data": result,
            "message": f"Example {module_name} exited with code {result['returncode']}",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }


def cmd_example_show(name):
    """Show the source code of an example.

    Args:
        name: Example name.

    Returns:
        Dict with status and source code.
    """
    try:
        examples = list_examples()
        matches = [e for e in examples if e["name"] == name]
        if not matches:
            matches = [e for e in examples if name in e["name"]]
        if not matches:
            return {
                "status": "error",
                "data": {},
                "message": f"Example not found: {name}",
            }

        path = matches[0]["path"]
        with open(path) as f:
            source = f.read()

        return {
            "status": "ok",
            "data": {
                "name": matches[0]["name"],
                "module": matches[0]["module"],
                "path": path,
                "source": source,
                "line_count": source.count("\n") + 1,
            },
            "message": f"Source of {matches[0]['name']} ({source.count(chr(10)) + 1} lines)",
        }
    except Exception as e:
        return {
            "status": "error",
            "data": {},
            "message": str(e),
        }
