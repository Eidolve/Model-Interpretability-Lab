# Using the lab from a host

The lab is one Python package with three entry points onto the same actions.

## Command line

```bash
mil --space /research ACTION ...        # JSON on stdout, progress on stderr
mil request payload.json                # one request as a JSON object; `-` reads stdin
```

`--space` (or `MIL_RESEARCH_SPACE`) is the persistent research space. `--lang zh-CN` selects Chinese titles, summaries, rules and guidance, and the Chinese version of a guide where there is one (`NAME.zh-CN.md` beside `NAME.md`). `--extension FILE` adds entries to the catalogue (see `extending.md`).

## JSON API

```python
from mil.api import request
request({"action": "plan", "space": "/research", "selections": ["bundle:circuit-study"]})
```

Actions: `start`, `resume`, `browse`, `search`, `methods`, `rules`, `papers`, `resources`, `describe`, `context`, `design`, `plan`, `prepare`, `installed`, `bind`, `remove`, `reference`, `run`, `exec`, `project`, `index`, `lookup`, `connect`, `behavior`, `self`, `trajectory`, `export`.

Selections are module ids, `field:F`, `direction:F/D`, `bundle:B` or `all`.

## MCP

```bash
python connect/server.py                # stdio; the space comes from MIL_RESEARCH_SPACE
```

27 tools named `mil_<action>`, resources `mil://catalog`, `mil://methods`, `mil://papers`, `mil://operations`, `mil://rules`, `mil://knowledge/<guide>`, `mil://workflows/<name>`, and the prompts `mil_design`, `mil_interpret`, `mil_profile`, `mil_challenge`, `mil_decision` and `mil_handover`. The server uses only the standard library; studies run in a worker process under the interpreter bound to `torch-core`.

A result that is an object carries `guidance`: at most five rules, in the request's language, that apply to what was just done. A host can show them beside the result; the report of a study already ends with them.

## plugin.json

The root `plugin.json` carries the name, bilingual presentation, the skills folder, the MCP entry and the preparation commands (`plan`, `prepare`, `installed`, `remove`), written with `${RESEARCH_PYTHON}`, `${PACKAGE_ROOT}` and `${WORKSPACE_ROOT}` for the host to fill in. The catalogue's `titles` and `summaries` carry `en` and `zh-CN`.

`mil export --output DIR SELECTION...` writes a self-contained package (runtime, the selected modules' skills, `plugin.json`, `mcp.json`) for a host that installs plugins from a folder.

## Where files go

Under `<space>/System`: `skills/`, `knowledge/mil/`, `workflows/mil/`, `prompts/mil/`, `software/mil/`, `databases/mil/`, `models/mil/`, `cache/mil/`, `plugins/mil/`. A host with its own layout passes `"layout": {"knowledge": "...", ...}` in a request.

## Software

Python components share one environment at `System/software/mil/python`; a component marked `isolated` (circuit-tracer, whose pins conflict with TransformerLens 4) gets its own. An interpreter that already has a component is reused: `mil bind torch-core /path/to/python`, or `"existing": [{"command": ["/path/to/python"]}]` in `plan` and `prepare`. `mil exec COMPONENT -- ARGS` runs a command with a component's interpreter.

Services (a Hugging Face account, NDIF, a chat endpoint) are connected by the host. Keys are read from the environment: the connectors use `HF_TOKEN`, `NEURONPEDIA_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` when set; `mil behavior run` uses `OPENAI_BASE_URL` and `OPENAI_API_KEY`, or the endpoint and variable given with `--endpoint` and `--key-env`.
