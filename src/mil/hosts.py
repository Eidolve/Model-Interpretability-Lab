"""Package the environment for another host: skills, the stdio service and its configuration."""

import json
import shutil
import sys
from pathlib import Path

from . import __version__
from .catalog import write_json


def environment_metadata(package_prefix="src/mil"):
    value = json.loads((Path(__file__).parent / "data/environment.json").read_text(encoding="utf-8"))
    for resource in value["resources"]:
        if "package_path" in resource:
            resource["package_path"] = resource["package_path"].replace("src/mil/", package_prefix + "/", 1)
            resource["repository_path"] = resource["package_path"]
    return value


def export(manager, output, selections=()):
    """Write a self-contained plugin directory: ``plugin.json``, ``mcp.json``, ``server.py``, runtime and selected skills."""
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose an empty directory for the exported package")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(__file__).parent, root / "runtime" / "mil", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    modules = manager.catalog.select(selections or ["all"])
    skills = sorted({manager.catalog.modules[m].get("skill") for m in modules} - {None})
    for name in skills:
        shutil.copytree(root / "runtime" / "mil" / "data" / "skills" / name, root / "skills" / name)
    (root / "server.py").write_text(
        'from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).parent / "runtime"))\n'
        'from mil.mcp import serve\nserve()\n', encoding="utf-8")
    server = {"command": sys.executable, "args": ["-B", str(root / "server.py")],
              "env": {"MIL_RESEARCH_SPACE": str(manager.layout.space)}}
    write_json(root / "mcp.json", {"mcpServers": {"mil": server}})
    metadata = environment_metadata("runtime/mil")
    write_json(root / "plugin.json", {
        "name": "model-interpretability-lab", "version": __version__, "display_name": "MIL",
        "description": metadata["presentation"]["en"]["summary"],
        "homepage": "https://github.com/Cherish0925/Model-Interpretability-Lab",
        "skills": ["skills/" + s for s in skills], "environment": metadata,
        "mcpServers": {"mil": {"transport": "stdio", "command": "${RESEARCH_PYTHON}", "args": ["-B", "${PACKAGE_ROOT}/server.py"],
                               "env": {"MIL_RESEARCH_SPACE": "${WORKSPACE_ROOT}", "PYTHONUTF8": "1"}}}})
    (root / "README.md").write_text(
        "# MIL host package\n\nRegister `mcp.json` with any stdio MCP client, or import `plugin.json` where plugins are "
        "supported. Set `MIL_RESEARCH_SPACE` to the persistent research space. The skills are in `skills/`.\n", encoding="utf-8")
    return {"package": str(root), "mcp": str(root / "mcp.json"), "plugin": str(root / "plugin.json"), "skills": skills}
