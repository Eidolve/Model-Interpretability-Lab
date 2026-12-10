"""One JSON request surface for the command line, MCP and any host."""

import json
from pathlib import Path

from .catalog import Catalog, read_json
from .manager import Manager


def _json(value, base="."):
    """A value given inline, or the path of a JSON / JSONL file."""
    if not isinstance(value, str):
        return value
    path = Path(base) / value
    if path.suffix == ".jsonl":
        from .behavior import read_jsonl
        return read_jsonl(path)
    return read_json(path)


def request(payload, progress=None):
    """Carry out one action. A result that is an object also carries ``guidance``: the few rules that apply to what was just done."""
    catalog = Catalog(payload.get("extension"))
    manager = Manager(payload.get("space"), payload.get("layout"), catalog)
    result = _act(payload, catalog, manager, progress)
    if isinstance(result, dict) and "error" not in result:
        chosen = catalog.guidance(_moments(payload, result), payload.get("language", "en"), limit=5 if payload["action"] == "run" else 4)
        if chosen:
            result["guidance"] = chosen
            if payload["action"] == "run" and result.get("report"):
                _append(result["report"], chosen, payload.get("language", "en"))
    return result


def _moments(payload, result):
    """Names of what was just done, from the general to the particular: ``run``, ``run:probe``, ``behavior:score:context``."""
    action = payload["action"]
    moments = {action}
    if action == "run":
        study = _json(payload["study"])
        moments |= {"run:" + task.get("operation", "") for task in study.get("tasks", [])}
        moments |= {"run:substitute" for task in study.get("tasks", []) if task.get("substitute")}
        moments |= {"run:score:by" for task in study.get("tasks", []) if task.get("operation") == "score" and task.get("by")}
        moments |= {"run:under" for task in study.get("tasks", []) if task.get("under")}
    elif action == "behavior":
        step = payload.get("step", "items")
        design = result.get("design") or payload.get("design")
        moments |= {"behavior:" + step} | ({f"behavior:{step}:{design}"} if design else set())
    elif action == "trajectory":
        moments.add("trajectory:" + payload.get("what", "summary"))
    elif action == "reference":
        moments |= {"reference:" + key for key in ("steps", "sources", "dose") if payload.get(key)}
    return moments


def _append(report, chosen, language):
    """The rules that apply to what was run, at the end of the report, where its reader meets them."""
    title = "规范：下结论之前" if language == "zh-CN" else "Before concluding"
    lines = ["", f"## {title}", ""] + [f"- {rule['rule']} *{rule['why']}*" for rule in chosen]
    with open(report, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _act(payload, catalog, manager, progress=None):
    action = payload["action"]
    language = payload.get("language", "en")
    selections = payload.get("selections", [])

    if action == "browse":
        return catalog.browse(payload.get("field"), language)
    if action == "search":
        return catalog.search(payload.get("query", ""), payload.get("field"), payload.get("direction"), payload.get("kind"), language)
    if action == "methods":
        return catalog.methods(payload.get("query", ""), payload.get("family"), True if payload.get("runnable") else None)
    if action == "rules":
        if payload.get("map"):
            return catalog.rules_map(language)
        return catalog.rules(payload.get("area"), payload.get("kind"), payload.get("query", ""), language,
                             payload.get("stage"), payload.get("role"), payload.get("moment"), payload.get("audience"))
    if action == "papers":
        if payload.get("arxiv"):
            return _compare_with_arxiv(catalog)
        return catalog.papers(payload.get("query", ""), payload.get("topic"), payload.get("limit", 30))
    if action == "resources":
        kind = payload.get("kind")
        return [r for r in catalog.resources.values() if not kind or r["kind"] == kind]
    if action == "describe":
        return catalog.operations(payload.get("operation"))
    if action == "context":
        return manager.context(selections, language)
    if action == "plan":
        return manager.plan(selections, payload.get("existing", []))
    if action == "prepare":
        return manager.prepare(selections, payload.get("existing", []), payload.get("software", True), payload.get("options"), progress)
    if action == "installed":
        return manager.installed()
    if action == "bind":
        return manager.bind(payload["component"], payload["command"], payload.get("environment"))
    if action in ("remove", "uninstall"):
        return manager.remove(selections)
    if action == "exec":
        return manager.execute(payload["component"], payload.get("arguments", []), payload.get("cwd"), payload.get("timeout", 3600))
    if action == "run":
        base = payload.get("base") or (str(Path(payload["study"]).parent) if isinstance(payload["study"], str) else ".")
        if not payload.get("output"):
            raise ValueError("run needs `output`: the folder that receives results.json, results.md and the figures")
        return manager.run_study(_json(payload["study"]), payload["output"], base, progress)
    if action == "reference":
        if not payload.get("name"):
            from .lab_index import REFERENCES
            return REFERENCES
        return manager.reference(payload["name"], payload.get("seed", 0), progress, payload.get("steps"), payload.get("sources"), payload.get("dose"))
    if action == "project":
        from .project import create
        return create(payload["path"], payload["title"], payload.get("brief"), selections, catalog, language, payload.get("mode", "together"))
    if action == "resume":
        from .project import resume
        return resume(payload["path"], catalog, language)
    if action == "start":
        from .project import start
        return start(catalog, payload.get("role"), language)
    if action == "design":
        from .project import design
        return design(catalog, payload["brief"], language)
    if action in ("index", "lookup"):
        from . import knowledge
        if action == "index":
            return knowledge.build(manager, selections)
        return knowledge.search(manager, payload["query"], payload.get("limit", 20), payload.get("kind"))
    if action == "connect":
        from .connectors import search
        return search(payload["provider"], payload.get("query", ""), payload.get("limit", 10), payload.get("options"))
    if action == "behavior":
        result = _behavior(payload)
        if payload.get("save") and payload.get("step") in KEPT:
            result["saved"] = _keep(manager, payload["save"], payload["step"] + (":" + payload["design"] if payload.get("design") else ""), result)
        return result
    if action == "self":
        return _kept(manager, payload.get("name"))
    if action == "trajectory":
        from . import trajectory
        records = _json(payload["records"])
        if payload.get("what", "summary") == "summary":
            return trajectory.summary(records)
        if payload["what"] == "branches":
            return trajectory.branches(records, payload.get("baseline", "continue"))
        if payload["what"] == "delivery":
            return trajectory.delivery(records)
        if payload["what"] == "scene":
            made = trajectory.scene(records, payload["run"], payload["step"])
            if payload.get("output"):
                Path(payload["output"]).parent.mkdir(parents=True, exist_ok=True)
                Path(payload["output"]).write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                return {"file": payload["output"], "blocks": len(made["items"][0]["blocks"]), "options": len(made["items"][0]["options"]),
                        "next": f"mil behavior requests context --items {payload['output']} --auto --repeats 5 --output requests.jsonl"}
            return made
        if payload["what"] == "rows":
            rows = trajectory.probe_rows(records)
            if payload.get("output"):
                from .behavior import write_jsonl
                return {"rows": len(rows), "file": write_jsonl(payload["output"], rows)}
            return rows
        raise ValueError("what is summary, branches, rows, delivery or scene")
    if action == "export":
        from .hosts import export
        return export(manager, payload["output"], selections)
    raise ValueError("Unknown action: " + action)


KEPT = ("score", "profile", "calibrate", "cross", "frontier", "compare", "sweep", "team")


def _store(manager, name):
    return manager.layout["databases"] / "profiles" / f"{name}.json"


def _keep(manager, name, key, result):
    """Keep a result about a model or agent in the research space, under its name."""
    from datetime import datetime, timezone
    path = _store(manager, name)
    kept = read_json(path) if path.exists() else {"name": name, "results": {}}
    kept["results"][key] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "result": {k: v for k, v in result.items() if k != "records"}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return str(path)


def _kept(manager, name=None):
    """What has been measured about a model or agent: for a person choosing how to use it, and for the agent itself before a task."""
    folder = manager.layout["databases"] / "profiles"
    if not name:
        return {"names": sorted(p.stem for p in folder.glob("*.json"))} if folder.exists() else {"names": []}
    path = _store(manager, name)
    if not path.exists():
        raise ValueError(f"Nothing is kept under {name}; add --save {name} to a behavior step that scores or tabulates")
    return read_json(path)


def _behavior(payload):
    """``step``: items | requests | rows | second | run | simulate | score | compare | sweep | cross | frontier | profile | calibrate."""
    from . import behavior
    step = payload.get("step", "items")
    if step == "items":
        if payload.get("design"):
            return behavior.items(payload["design"])
        return [{"set": p.stem, "design": read_json(p).get("design", p.stem), "note": read_json(p).get("note", ""),
                 "items": len(read_json(p)["items"])} for p in sorted(behavior.DATA.glob("*.json"))]
    if step == "requests":
        chosen = behavior.items(payload.get("items") or payload["design"])
        if payload["design"] == "revision":
            if payload.get("prior") == "own":
                requests = behavior.revision_first(chosen)
            else:
                requests = behavior.revision_requests(chosen, repeats=payload.get("repeats", 1))
        elif payload["design"] == "discrimination":
            requests = behavior.discrimination_requests(chosen, repeats=payload.get("repeats", 1), seed=payload.get("seed", 0))
        elif payload["design"] == "context":
            requests = behavior.context_requests(chosen, payload.get("repeats", 1), bool(payload.get("auto")), payload.get("tools", "text"))
        else:
            raise ValueError("design is revision, discrimination or context")
        return _written(payload, requests)
    if step == "rows":
        from . import scenes
        return _written(payload, scenes.rows(behavior.items(payload.get("items") or "context"), behavior.LETTERS))
    if step == "second":
        chosen = behavior.items(payload.get("items") or "revision")
        return _written(payload, behavior.revision_second(chosen, _json(payload["requests"]), _json(payload["responses"])))
    if step in ("run", "simulate"):
        requests = _json(payload["requests"])
        if step == "run":
            responses = behavior.run(requests, payload["model"], payload.get("endpoint"), payload.get("key_env", "OPENAI_API_KEY"),
                                     payload.get("temperature", 0.0), payload.get("max_tokens", 600), payload.get("workers", 4))
        else:
            responses = behavior.simulate(requests, **payload.get("tendencies", {}))
        failed = sum(1 for r in responses if "error" in r)
        return {**_written(payload, responses), "failed": failed}
    if step == "score":
        result = behavior.score(_json(payload["requests"]), _json(payload["responses"]))
        records = result.pop("records")
        if payload.get("output"):
            result["records_file"] = behavior.write_jsonl(payload["output"], records)
        return result
    if step == "compare":
        return behavior.compare(_json(payload["records"]), payload["outcome"], payload.get("condition", "condition"), payload.get("unit", "item"))
    if step == "sweep":
        return behavior.sweep(_json(payload["records"]), payload["factor"], payload["outcome"])
    if step == "cross":
        return behavior.cross(_json(payload["records"]), payload.get("rows", "model"), payload.get("columns", "harness"),
                              payload.get("outcome", "outcome"), payload.get("unit", "task"), payload.get("cost"))
    if step == "profile":
        return behavior.profile(_json(payload["records"]), payload.get("ability", "ability"), payload.get("condition", "condition"),
                                payload.get("outcome", "outcome"), payload.get("unit", "task"), payload.get("support", "support"),
                                payload.get("usual"), payload.get("alone", "alone"), payload.get("cost"))
    if step == "calibrate":
        return behavior.calibrate(_json(payload["records"]), payload.get("confidence", "confidence"), payload.get("outcome", "outcome"),
                                  int(payload.get("bins", 5)))
    if step == "team":
        return behavior.team(_json(payload["records"]), payload.get("task", "task"), payload.get("member", "member"),
                             payload.get("outcome", "outcome"), payload.get("score"), payload.get("arrangement"), payload.get("cost"),
                             prediction=payload.get("prediction"), target=payload.get("target"), binary=payload.get("binary", False),
                             baseline=payload.get("baseline", "vote"))
    if step == "frontier":
        by = payload.get("by") or ["model", "harness"]
        return behavior.frontier(_json(payload["records"]), by.split(",") if isinstance(by, str) else by,
                                 payload.get("outcome", "outcome"), payload.get("cost", "cost"))
    raise ValueError("Unknown behaviour step: " + step)


def _compare_with_arxiv(catalog):
    """Titles of the entries not yet opened, beside the titles arXiv holds for their identifiers."""
    import re

    from .connectors import arxiv

    def plain(title):
        return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()

    entries = [p for p in catalog.papers(limit=10000) if not p.get("opened") and "arxiv.org/abs/" in (p.get("url") or "")]
    same, different = 0, []
    for start in range(0, len(entries), 20):
        chunk = entries[start:start + 20]
        found = {r["id"].split("v")[0]: r["title"] for r in arxiv(options={"ids": [p["url"].rsplit("/", 1)[1] for p in chunk]}, limit=20)}
        for paper in chunk:
            title = found.get(paper["url"].rsplit("/", 1)[1])
            if title and plain(title) == plain(paper["title"]):
                same += 1
            else:
                different.append({"id": paper["id"], "listed": paper["title"], "arxiv": title, "url": paper["url"]})
    return {"compared": len(entries), "same_title": same, "different": different}


def _written(payload, rows):
    if payload.get("output"):
        from .behavior import write_jsonl
        return {"count": len(rows), "file": write_jsonl(payload["output"], rows)}
    return {"count": len(rows), "rows": rows}
