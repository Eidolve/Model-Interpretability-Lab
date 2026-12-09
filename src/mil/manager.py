"""Compose modules, prepare their software and place their files in the research space."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import software
from .catalog import Catalog, write_json
from .layout import Layout
from .state import State

AREAS = ("skills", "knowledge", "workflows", "prompts")


class Manager:
    def __init__(self, space=None, layout=None, catalog=None):
        self.layout = Layout(space, layout)
        self.catalog = catalog or Catalog()
        self.state = State(self.layout["software"] / "registry.sqlite")

    def components(self, selections):
        result = []
        for name in self.catalog.select(selections):
            for component in self.catalog.modules[name].get("components", []):
                if component not in result:
                    result.append(component)
        return result

    def _assets(self, name):
        module = self.catalog.modules[name]
        assets = []
        for area in ("knowledge", "workflows", "prompts"):
            for listed in module.get(area, []):
                for filename in (self.catalog.translations(listed) if area == "knowledge" else [listed]):
                    assets.append((self.layout[area] / filename, self.catalog.asset(area, filename).read_text(encoding="utf-8")))
        assets.append((self.layout["knowledge"] / "standards.md", self._standards()))
        if module.get("skill"):
            skill = module["skill"]
            assets.append((self.layout["skills"] / skill / "SKILL.md",
                           self.catalog.asset("skills", skill + "/SKILL.md").read_text(encoding="utf-8")))
        return assets

    def plan(self, selections=(), existing=()):
        """What preparing the selection would do. Nothing is written."""
        modules = self.catalog.select(selections)
        bindings = self.state.bindings()
        actions = []
        for name in self.components(modules):
            component = self.catalog.components[name]
            binding = software.find_existing(component, bindings, existing)
            if binding:
                action = "reuse"
            else:
                action = "install" if component["kind"] == "python" else "connect"
            root = self.layout["software"] / (name if component.get("isolated") else "python")
            actions.append({"component": name, "kind": component["kind"], "action": action, "binding": binding,
                            "requirements": component.get("requirements", []),
                            "destination": str(root) if component["kind"] == "python" else None,
                            "setup": component.get("setup")})
        assets = {}
        for name in modules:
            for path, content in self._assets(name):
                assets[str(path)] = len(content.encode("utf-8"))
        return {"modules": modules, "actions": actions, "assets": list(assets),
                "resources": [{"path": path, "kind": next((a for a in AREAS if Path(path).is_relative_to(self.layout[a])), "resource"),
                               "bytes": size} for path, size in assets.items()],
                "resource_bytes": sum(assets.values()), "layout": self.layout.describe()}

    def prepare(self, selections=(), existing=(), software_enabled=True, options=None, progress=None):
        """Place the selected modules' files and make their software available."""
        modules = self.catalog.select(selections)
        if not modules:
            return {"modules": [], "ready": [], "pending": [], "failed": [], "assets": []}
        known = {r["path"]: r["content"] for r in self.state.rows("assets")}
        prepared = []
        for name in modules:
            for path, content in self._assets(name):
                if path.exists() and path.read_text(encoding="utf-8") not in {content, known.get(str(path))}:
                    raise FileExistsError(f"This file has local edits; move it or keep it under another name: {path}")
                prepared.append((name, path, content))
        for _, path, content in prepared:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                path.write_text(content, encoding="utf-8")
        with self.state.connection() as con:
            for name in modules:
                con.execute("INSERT OR IGNORE INTO modules(id) VALUES (?)", (name,))
                con.execute("DELETE FROM module_components WHERE module=?", (name,))
                for component in self.components([name]):
                    con.execute("INSERT OR IGNORE INTO module_components VALUES (?,?)", (name, component))
            for name, path, content in prepared:
                con.execute("INSERT OR REPLACE INTO assets VALUES (?,?,?)", (name, str(path), content))
        ready, pending, failed = [], [], []
        for name in self.components(modules):
            component = self.catalog.components[name]
            binding = software.find_existing(component, self.state.bindings(), existing)
            if binding:
                self.state.bind(name, **binding)
                ready.append({"component": name, "status": "ready", **binding})
            elif not software_enabled:
                pending.append({"component": name, "status": "not_prepared"})
            else:
                try:
                    result = software.install(component, self.layout, options, progress)
                    if result["status"] == "ready":
                        self.state.bind(name, **{k: result[k] for k in ("command", "managed", "location", "environment")})
                        ready.append(result)
                    else:
                        pending.append(result)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    message = str(error)
                    if isinstance(error, subprocess.CalledProcessError):
                        message = f"{Path(error.cmd[0]).name} exited with status {error.returncode}"
                    failed.append({"component": name, "error": message})
        write_json(self.layout["software"] / "selection.json",
                   {"modules": self.installed()["modules"], "layout": self.layout.describe()})
        return {"modules": modules, "ready": ready, "pending": pending, "failed": failed,
                "assets": sorted({str(p) for _, p, _ in prepared}), "layout": self.layout.describe()}

    def installed(self):
        bindings = self.state.bindings()
        selected = sorted(r["id"] for r in self.state.rows("modules"))
        needed = {name: set() for name in selected}
        for row in self.state.rows("module_components"):
            needed.setdefault(row["module"], set()).add(row["component"])
        ready, failed = [], []
        for name, binding in bindings.items():
            command = binding["command"]
            if command and (Path(command[0]).is_file() or shutil.which(command[0])):
                ready.append({"component": name, "status": "ready", **binding})
            else:
                failed.append({"component": name, "error": "The registered executable is no longer there"})
        available = {row["component"] for row in ready}
        wanted = set().union(*needed.values()) if needed else set()
        return {"modules": selected, "ready_modules": [name for name in selected if needed[name] <= available],
                "bindings": bindings, "ready": ready,
                "pending": [{"component": name, "status": "not_prepared"} for name in sorted(wanted - bindings.keys())],
                "failed": failed}

    def _standards(self):
        """The rules as one page, English and Chinese, for hosts that read files."""
        from .catalog import DATA, read_json
        data = read_json(DATA / "standards.json")
        lines = ["# Rules with reasons · 规范、禁止与理由", "", "`mil rules [AREA]` returns the same content by area and language.", ""]
        for area, title in data["areas"].items():
            lines += [f"## {title['en']} · {title['zh-CN']}", ""]
            for rule in (r for r in data["rules"] if r["area"] == area):
                mark = "Do" if rule["kind"] == "do" else "Do not"
                stage = data["stages"][rule["stage"]]
                lines += [f"- `{rule['id']}` [{stage['en']} · {stage['zh-CN']}] **{mark}.** {rule['text']['en']} *{rule['why']['en']}*",
                          f"  {rule['text']['zh-CN']}（{rule['why']['zh-CN']}）"]
            lines.append("")
        lines += ["## By stage · 按阶段", ""]
        lines += [f"- {title['en']} · {title['zh-CN']}: " + ", ".join(f"`{r['id']}`" for r in data["rules"] if r["stage"] == stage)
                  for stage, title in data["stages"].items()]
        lines += ["", "## By role · 按角色", ""]
        lines += [f"- {title['en']} · {title['zh-CN']}: " + (", ".join(f"`{r['id']}`" for r in data["rules"] if role in r.get("roles", [])) or "the rules above apply · 适用以上全部")
                  for role, title in data["roles"].items()]
        lines.append("")
        return "\n".join(lines)

    def context(self, selections, language="en"):
        result = self.catalog.context(selections, language)
        bindings = self.state.bindings()
        used = {c for module in result["modules"] for c in module.get("components", [])}
        result["bindings"] = {k: v for k, v in bindings.items() if k in used}
        result["layout"] = self.layout.describe()
        return result

    def bind(self, component, command, environment=None):
        if component not in self.catalog.components:
            raise ValueError(f"Unknown component: {component}")
        if not software.probe(self.catalog.components[component], command, environment):
            raise ValueError(f"This command cannot supply {component}")
        self.state.bind(component, command, location=command[0], environment=environment)
        return self.state.bindings()[component]

    def remove(self, selections):
        """Remove selected modules. Shared files, edited files and software other modules use stay."""
        selected = set(self.catalog.select(selections))
        installed = set(self.installed()["modules"])
        for module in installed - selected:
            still = (set(self.catalog.select([module])) - {module}) & selected
            if still:
                raise ValueError(f"{module} still uses {', '.join(sorted(still))}")
        if not self.state.path.exists():
            return {"removed": [], "files": [], "retained": []}
        deleted, retained = [], []
        with self.state.connection() as con:
            rows = list(con.execute("SELECT * FROM assets"))
            affected = {r["component"] for r in con.execute("SELECT * FROM module_components") if r["module"] in selected}
            for name in selected:
                for table, column in (("modules", "id"), ("assets", "module"), ("module_components", "module")):
                    con.execute(f"DELETE FROM {table} WHERE {column}=?", (name,))
            in_use = {r[0] for r in con.execute("SELECT path FROM assets")}
            for row in rows:
                path = Path(row["path"])
                if row["module"] in selected and str(path) not in in_use and path.is_file():
                    if path.read_text(encoding="utf-8") == row["content"]:
                        path.unlink()
                        deleted.append(str(path))
                    else:
                        retained.append(str(path))
            needed = {r[0] for r in con.execute("SELECT component FROM module_components")}
            shared = {r["location"] for r in con.execute("SELECT * FROM bindings") if r["component"] in needed}
            for row in list(con.execute("SELECT * FROM bindings")):
                if row["component"] not in affected or row["component"] in needed:
                    continue
                location = Path(row["location"]).resolve() if row["location"] else None
                inside = location and location != self.layout["software"] and location.is_relative_to(self.layout["software"])
                if row["managed"] and inside and row["location"] not in shared and location.is_dir():
                    shutil.rmtree(location)
                    deleted.append(str(location))
                elif row["location"]:
                    retained.append(row["location"])
                con.execute("DELETE FROM bindings WHERE component=?", (row["component"],))
        return {"removed": sorted(selected & installed), "files": sorted(set(deleted)), "retained": sorted(set(retained))}

    # -- running ------------------------------------------------------------
    def _lab_python(self):
        binding = software.find_existing(self.catalog.components["torch-core"], self.state.bindings())
        if binding is None:
            raise RuntimeError("No interpreter with torch is available. Prepare a module that uses torch-core, "
                               "for example `mil prepare reference-models`, or bind one with `mil bind torch-core PYTHON`.")
        return binding

    def _worker(self, request, progress=None):
        binding = self._lab_python()
        env = {**os.environ, **binding["environment"]}
        env["PYTHONPATH"] = str(Path(__file__).parent.parent) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        process = subprocess.Popen([*binding["command"], "-m", "mil.lab.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
        output, errors = process.communicate(json.dumps(request, ensure_ascii=False))
        tail = []
        for line in errors.splitlines():
            try:
                value = json.loads(line)
            except ValueError:
                tail.append(line)
                continue
            if progress:
                progress(value)
        if process.returncode:
            raise RuntimeError("\n".join(tail[-6:]) or "The study did not start")
        return json.loads(output)

    def run_study(self, study, output, base=None, progress=None):
        return self._worker({"action": "study", "study": study, "output": str(Path(output).resolve()),
                             "base": str(Path(base or ".").resolve()), "root": str(self.layout["models"] / "reference")}, progress)

    def reference(self, name, seed=0, progress=None, steps=False, sources=False, dose=False):
        return self._worker({"action": "reference", "name": name, "seed": seed, "steps": bool(steps), "sources": bool(sources), "dose": bool(dose),
                             "root": str(self.layout["models"] / "reference")}, progress)

    def execute(self, component, arguments, cwd=None, timeout=3600):
        """Run a command with a prepared component's interpreter, for work the bundled operations do not cover."""
        binding = self.state.bindings().get(component)
        if binding is None:
            raise ValueError(f"Prepare or bind {component} first")
        run = subprocess.run([*binding["command"], *arguments], cwd=cwd, env={**os.environ, **binding["environment"]},
                             capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        return {"exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
