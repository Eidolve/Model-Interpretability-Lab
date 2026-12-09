"""Find an interpreter that already has a component, or prepare one.

Python components share one environment, ``<software>/python``, because nearly
all of them build on the same torch installation. A component marked
``isolated`` gets its own (its pins conflict with the others). ``command``
components are programs found on PATH; ``service`` components are accounts or
endpoints the host connects.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _interpreter(root):
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def probe(component, command, environment=None):
    """True when ``command`` can supply the component."""
    if not command or not all(isinstance(part, str) and part for part in command):
        return False
    kind = component["kind"]
    if kind == "python":
        script = "import importlib\n" + "".join(f"importlib.import_module({name!r})\n" for name in component.get("imports", []))
        args = [*command, "-c", script]
    elif kind == "command":
        args = [*command, *component.get("probe_args", ["--version"])]
    else:
        return False
    try:
        return subprocess.run(args, env={**os.environ, **(environment or {})}, capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_existing(component, bindings, existing=()):
    """A binding recorded earlier, an interpreter the host offered, or the current one."""
    candidates = [item for item in existing if not item.get("components") or component["id"] in item["components"]]
    if component["id"] in bindings:
        candidates.insert(0, bindings[component["id"]])
    if component["kind"] == "python":
        candidates += [entry for name, entry in bindings.items() if name != component["id"]]
        candidates.append({"command": [sys.executable]})
    elif component["kind"] == "command" and shutil.which(component["command"]):
        candidates.append({"command": [shutil.which(component["command"])]})
    seen = set()
    for item in candidates:
        command = item.get("command", [])
        key = tuple(command)
        if key in seen:
            continue
        seen.add(key)
        if probe(component, command, item.get("environment")):
            return {"command": command, "environment": item.get("environment", {}),
                    "location": item.get("location", command[0]), "managed": bool(item.get("managed", False))}
    return None


def install(component, layout, options=None, progress=None):
    options = options or {}
    progress = progress or (lambda message: None)
    name = component["id"]
    if component["kind"] != "python":
        return {"status": "connection_needed", "component": name,
                "instructions": component.get("setup", "Connect this resource in the host.")}
    root = layout["software"] / (name if component.get("isolated") else "python")
    interpreter = _interpreter(root)
    if not interpreter.exists():
        progress({"component": name, "step": "create_environment", "location": str(root)})
        subprocess.run([options.get("python") or sys.executable, "-m", "venv", str(root)], check=True, stdout=sys.stderr)
    args = [str(interpreter), "-m", "pip", "install", "--disable-pip-version-check", "--cache-dir", str(layout["cache"] / "pip")]
    if options.get("offline"):
        args.append("--no-index")
    if options.get("find_links"):
        args += ["--find-links", str(options["find_links"])]
    if options.get("index_url"):
        args += ["--index-url", str(options["index_url"])]
    progress({"component": name, "step": "install_packages", "requirements": component["requirements"]})
    subprocess.run(args + component["requirements"], check=True, stdout=sys.stderr, timeout=options.get("timeout", 3600))
    binding = {"command": [str(interpreter)], "managed": True, "location": str(root), "environment": {}}
    if not probe(component, binding["command"]):
        raise RuntimeError(f"The prepared interpreter cannot import {', '.join(component.get('imports', []))}")
    return {"status": "ready", "component": name, **binding}
