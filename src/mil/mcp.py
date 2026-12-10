"""MCP server on stdio. Browsing and guidance need only the standard library."""

import json
import sys

from . import __version__
from .api import request
from .catalog import DATA

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
OBJECT = {"type": "object"}
SELECTIONS = {"type": "array", "items": STRING, "description": "module ids, field:F, direction:F/D, bundle:B or all"}
RECORDS = {"description": "rows inline, or the path of a .json / .jsonl file"}

TOOLS = {
    "browse": ("Fields, directions and bundles of the lab", {"field": STRING}, []),
    "search": ("Find modules by words", {"query": STRING, "field": STRING, "direction": STRING, "kind": STRING}, []),
    "methods": ("Method cards: what each method answers, what it cannot show, the reference it needs",
                {"query": STRING, "family": STRING, "runnable": {"type": "boolean"}}, []),
    "rules": ("What to do and what not to do in a study, each with its reason, by area",
              {"area": STRING, "kind": {"enum": ["do", "do-not"]}, "query": STRING, "stage": STRING, "role": STRING, "moment": STRING,
               "audience": STRING, "map": {"type": "boolean", "description": "how the rules divide by area, stage, role, audience and moment"}}, []),
    "papers": ("The curated paper list", {"query": STRING, "topic": STRING, "limit": INTEGER}, []),
    "resources": ("A small trained model to fetch, open models with dictionaries, benchmarks, datasets and services", {"kind": STRING}, []),
    "describe": ("Operations a study can run, with arguments and a complete example", {"operation": STRING}, []),
    "context": ("Guides, skills, operations and method cards for selected modules", {"selections": SELECTIONS}, ["selections"]),
    "design": ("Routes from a research question to modules and first experiments",
               {"brief": {"type": "object", "properties": {"question": STRING, "access": {"enum": ["weights", "api", "agent"]}}}}, ["brief"]),
    "plan": ("What preparing a selection would install and where", {"selections": SELECTIONS, "existing": {"type": "array", "items": OBJECT}}, ["selections"]),
    "prepare": ("Place the selected modules' files and make their software available",
                {"selections": SELECTIONS, "software": {"type": "boolean"}, "existing": {"type": "array", "items": OBJECT}, "options": OBJECT}, ["selections"]),
    "installed": ("Prepared modules and interpreters", {}, []),
    "bind": ("Use an existing interpreter or program for a component", {"component": STRING, "command": {"type": "array", "items": STRING}, "environment": OBJECT}, ["component", "command"]),
    "uninstall": ("Remove selected modules; shared and edited files stay", {"selections": SELECTIONS}, ["selections"]),
    "reference": ("Reference models with a known mechanism; with a name, train it and return what was measured", {"name": STRING, "seed": INTEGER, "steps": {"type": "boolean", "description": "the mechanism through training, per saved step (modadd)"},
                   "sources": {"type": "boolean", "description": "training-data attribution where the source example is known (modadd)"},
                   "dose": {"type": "boolean", "description": "steering where the response to each dose is known (belief)"}}, []),
    "run": ("Run a study: a model, its data and a list of operations", {"study": {"description": "the study object, or the path of its JSON file"}, "output": STRING, "base": STRING}, ["study", "output"]),
    "exec": ("Run a command with a prepared component's interpreter", {"component": STRING, "arguments": {"type": "array", "items": STRING}, "cwd": STRING, "timeout": INTEGER}, ["component"]),
    "start": ("The way into the lab for one kind of user (agent, researcher, scientist, engineer, newcomer, reader): what it needs, the steps, "
              "the rules written for it. Without a role: the kinds", {"role": STRING}, []),
    "project": ("Create a project folder with a brief, a state page and a first study",
                {"path": STRING, "title": STRING, "brief": OBJECT, "selections": SELECTIONS, "mode": {"enum": ["alone", "together", "team"]}}, ["path", "title"]),
    "resume": ("Call first when starting or continuing work in a project: its state page, brief, studies, latest results and the rules for a long project",
               {"path": STRING}, ["path"]),
    "index": ("Build the local search index for selected modules", {"selections": SELECTIONS}, ["selections"]),
    "lookup": ("Search guides, method cards and papers in the local index", {"query": STRING, "kind": STRING, "limit": INTEGER}, ["query"]),
    "connect": ("Query arXiv, OpenAlex, Semantic Scholar, the Hugging Face Hub or Neuronpedia",
                {"provider": {"enum": ["arxiv", "openalex", "semanticscholar", "huggingface", "neuronpedia"]}, "query": STRING, "limit": INTEGER, "options": OBJECT}, ["provider"]),
    "behavior": ("Behavioural experiments (designs revision, discrimination, context) and tables of records: "
                 "items, requests, rows, second, run, simulate, score, compare, sweep, cross, frontier, profile, calibrate, team",
                 {"step": {"enum": ["items", "requests", "rows", "second", "run", "simulate", "score", "compare", "sweep", "cross", "frontier",
                                    "profile", "calibrate", "team"]}, "design": STRING,
                  "items": STRING, "requests": RECORDS, "responses": RECORDS, "records": RECORDS, "output": STRING, "repeats": INTEGER,
                  "prior": STRING, "model": STRING, "endpoint": STRING, "key_env": STRING, "tendencies": OBJECT, "outcome": STRING,
                  "condition": STRING, "unit": STRING, "factor": STRING, "rows": STRING, "columns": STRING, "cost": STRING,
                  "by": STRING, "ability": STRING, "support": STRING, "usual": STRING, "alone": STRING, "confidence": STRING,
                  "task": STRING, "member": STRING, "score": STRING, "arrangement": STRING,
                  "prediction": STRING, "target": STRING, "binary": {"type": "boolean"},
                  "baseline": {"enum": ["vote", "majority", "plurality", "summed_score", "best_on_other_tasks"]},
                  "save": STRING, "auto": {"type": "boolean"}, "tools": {"enum": ["text", "native"]}}, ["step"]),
    "self": ("What has been measured about a model or agent and kept (levels, what help adds, forecasts against outcomes); "
             "an agent reads its own before a task. Without a name: the names kept", {"name": STRING}, []),
    "trajectory": ("Agent run records: summary, branches from one decision point, rows for a probe study, what reached the model of each tool result, "
                   "or one recorded step as a scene for the context design",
                   {"what": {"enum": ["summary", "branches", "rows", "delivery", "scene"]}, "run": STRING, "step": INTEGER, "records": RECORDS, "baseline": STRING, "output": STRING}, ["what", "records"]),
    "export": ("Write a plugin package for another host", {"output": STRING, "selections": SELECTIONS}, ["output"]),
}
WRITES = {"prepare", "bind", "uninstall", "reference", "run", "exec", "project", "index", "export", "behavior", "trajectory"}
PROMPTS = {"mil_design": ("design.md", "question", "Turn a question about a model into competing explanations and experiments"),
           "mil_interpret": ("interpret.md", "results", "Read results against their reference measurements"),
           "mil_profile": ("profile.md", "ability", "Plan the measurements that characterise an ability at three levels"),
           "mil_challenge": ("challenge.md", "finding", "List the other explanations of a finding and the experiments that separate them"),
           "mil_decision": ("decision.md", "decision", "Bring a decision to a person: options, costs, your own choice, what would change it"),
           "mil_team": ("team.md", "team", "Plan the measurements of what a team of agents adds to one agent, and through what"),
           "mil_improvement": ("improvement.md", "change", "Plan the measurements of whether a change improved a system, and at which level"),
           "mil_handover": ("handover.md", "project", "Rewrite the state page so that a later session, another agent or a person can continue")}


def _resources():
    fixed = [("catalog", "Fields, directions and modules", "catalog.json"), ("methods", "Method cards", "methods.json"),
             ("papers", "Paper list", "papers.json"), ("operations", "Study operations", "operations.json"),
             ("rules", "Rules with reasons", "standards.json")]
    result = [{"uri": "mil://" + name, "name": title, "mimeType": "application/json", "_path": path} for name, title, path in fixed]
    result += [{"uri": f"mil://knowledge/{p.name}", "name": p.stem, "mimeType": "text/markdown", "_path": "knowledge/" + p.name}
               for p in sorted((DATA / "knowledge").glob("*.md"))]
    result += [{"uri": f"mil://workflows/{p.name}", "name": p.stem, "mimeType": "application/json", "_path": "workflows/" + p.name}
               for p in sorted((DATA / "workflows").glob("*.json"))]
    return result


def dispatch(method, params):
    if method == "initialize":
        wanted = params.get("protocolVersion")
        return {"protocolVersion": wanted if wanted in {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"} else "2025-06-18",
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "mil", "version": __version__},
                "instructions": "Begin with mil_start (the way in for your role) or, inside a project, mil_resume. Results carry "
                                "`guidance`: the rules that apply to what was just done. Load context only for the modules in use; "
                                "run a method on its reference model before an unknown one; keep project files outside System."}
    if method == "ping":
        return {}
    if method == "tools/list":
        tools = []
        for name, (description, properties, required) in TOOLS.items():
            tools.append({"name": "mil_" + name, "description": description,
                          "inputSchema": {"type": "object", "properties": {**properties, "space": STRING, "layout": OBJECT, "language": STRING},
                                          "required": required, "additionalProperties": False},
                          "annotations": {"readOnlyHint": name not in WRITES, "destructiveHint": name == "uninstall",
                                          "openWorldHint": name in {"connect", "prepare", "behavior"}}})
        return {"tools": tools}
    if method == "tools/call":
        action = params["name"].removeprefix("mil_")
        if action not in TOOLS:
            raise ValueError("Unknown tool: " + params["name"])
        try:
            value = request({**params.get("arguments", {}), "action": action})
            structured = value if isinstance(value, dict) else {"items": value}
            failed = action == "prepare" and bool(value.get("failed"))
            return {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
                    "structuredContent": structured, "isError": failed}
        except Exception as error:
            return {"content": [{"type": "text", "text": f"{type(error).__name__}: {error}"}], "isError": True}
    if method == "resources/list":
        return {"resources": [{k: v for k, v in r.items() if not k.startswith("_")} for r in _resources()]}
    if method == "resources/templates/list":
        return {"resourceTemplates": []}
    if method == "resources/read":
        resource = next((r for r in _resources() if r["uri"] == params["uri"]), None)
        if resource is None:
            raise ValueError("Unknown resource: " + params["uri"])
        return {"contents": [{"uri": resource["uri"], "mimeType": resource["mimeType"],
                              "text": (DATA / resource["_path"]).read_text(encoding="utf-8")}]}
    if method == "prompts/list":
        return {"prompts": [{"name": name, "description": description,
                             "arguments": [{"name": argument, "required": True}]} for name, (_, argument, description) in PROMPTS.items()]}
    if method == "prompts/get":
        filename, argument, _ = PROMPTS[params["name"]]
        body = (DATA / "prompts" / filename).read_text(encoding="utf-8") + "\n\n" + params.get("arguments", {}).get(argument, "")
        return {"messages": [{"role": "user", "content": {"type": "text", "text": body}}]}
    raise NotImplementedError("Unknown MCP method: " + method)


def serve():
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        message = None
        try:
            message = json.loads(line)
            if "id" not in message:
                continue
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": dispatch(message["method"], message.get("params", {}))}
        except Exception as error:
            code = -32700 if isinstance(error, json.JSONDecodeError) else -32601 if isinstance(error, NotImplementedError) else -32602
            reply = {"jsonrpc": "2.0", "id": message.get("id") if isinstance(message, dict) else None,
                     "error": {"code": code, "message": str(error)}}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    serve()
