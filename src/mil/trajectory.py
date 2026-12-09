"""Records of agent runs: the steps of each run, and branches replayed from one decision point.

Steps (one JSON object per line)
    {"run": "r17", "step": 3, "prompt": "<everything the model saw at this step>",
     "action": "<what it did>", "outcome": 1}
    ``outcome`` is the run's final result, repeated on each of its steps.

Branches (one JSON object per line)
    {"point": "r17@3", "branch": "continue", "outcome": 0.4, "cost": {"minutes": 12}, "signal": 0.81}
    Several branches share a ``point``: the same saved state continued in different
    ways (alone, after one more observation, after one human judgement). Repeats of
    one branch from one point are averaged.
    ``signal`` is any number that was available at that point.

A step may also carry ``messages`` (the chat as sent: ``role`` and ``content``, tool
messages with ``name``) and ``candidates`` (next actions that were possible, each
``{"kind", "text"}``, with ``chosen`` naming the kind that was taken). ``scene`` turns such a
step into a scene for the context design, so that a real decision point can be run again with
a record moved, cut, summarised or left out.

Tool results (one JSON object per line)
    {"run": "r17", "step": 3, "tool": "list_processes", "raw": "<what the tool returned>",
     "delivered": "<what was put in the model's context>"}
    ``raw_chars`` and ``delivered_chars`` may stand in for the texts.
"""

import json
from pathlib import Path
from statistics import median

from . import stats


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _fields(records, names, kind):
    missing = [name for name in names if not records or name not in records[0]]
    if missing:
        raise ValueError(f"These are not {kind} records: no field {', '.join(missing)}. The two formats are at the top of mil/trajectory.py.")


def summary(steps):
    """Runs, their outcomes and lengths, and the outcome of runs that reached each step."""
    _fields(steps, ("run", "step", "outcome"), "step")
    runs = {}
    for row in steps:
        runs.setdefault(row["run"], []).append(row)
    lengths = [max(r["step"] for r in rows) + 1 for rows in runs.values()]
    outcomes = [float(rows[0]["outcome"]) for rows in runs.values()]
    low, high = stats.bootstrap(outcomes)
    by_length = {}
    for length, outcome in zip(lengths, outcomes):
        by_length.setdefault(length, []).append(outcome)
    return {"runs": len(runs), "steps": len(steps),
            "outcome": {"mean": round(stats.mean(outcomes), 4), "low": round(low, 4), "high": round(high, 4)},
            "length": {"mean": round(stats.mean(lengths), 2), "median": median(lengths), "longest": max(lengths)},
            "outcome_by_length": [{"steps": length, "runs": len(values), "mean_outcome": round(stats.mean(values), 4)}
                                  for length, values in sorted(by_length.items())]}


def probe_rows(steps, keep=("run", "step", "outcome")):
    """Rows for a study on a text model: each step's prompt with its run, step and outcome as labels.

    Split by ``run`` when fitting, so no run has steps on both sides, and fit
    per ``step`` to see when the outcome becomes readable.
    """
    _fields(steps, ("run", "step", "prompt"), "step")
    return [{"prompt": row["prompt"], **{key: row[key] for key in keep if key in row}} for row in steps]


def branches(records, baseline="continue"):
    """What each way of continuing from the same point is worth.

    Outcomes and costs per branch, each branch's difference from ``baseline``
    matched on the decision point, and, where records carry a ``signal``, how
    well that number told in advance at which points another branch would do better.
    """
    _fields(records, ("point", "branch", "outcome"), "branch")
    names = sorted({r["branch"] for r in records})
    points = {}
    for r in records:
        points.setdefault(r["point"], {}).setdefault(r["branch"], []).append(r)

    def outcome(rows):
        return stats.mean([float(r["outcome"]) for r in rows])

    result = {"points": len(points), "branches": {}, "against_" + baseline: {}}
    for name in names:
        rows = [r for r in records if r["branch"] == name]
        per_point = [outcome(p[name]) for p in points.values() if name in p]
        low, high = stats.bootstrap(per_point)
        entry = {"runs": len(rows), "points": len(per_point), "outcome": round(stats.mean(per_point), 4),
                 "low": round(low, 4), "high": round(high, 4)}
        for key in sorted({k for r in rows for k in r.get("cost", {})}):
            entry["mean_" + key] = round(stats.mean([float(r["cost"][key]) for r in rows if key in r.get("cost", {})]), 4)
        result["branches"][name] = entry
    for name in names:
        if name == baseline:
            continue
        shared = [p for p in points.values() if name in p and baseline in p]
        if not shared:
            continue
        gain = [outcome(p[name]) - outcome(p[baseline]) for p in shared]
        low, high = stats.bootstrap(gain)
        entry = {"points": len(shared), "gain": round(stats.mean(gain), 4), "low": round(low, 4), "high": round(high, 4),
                 "share_of_points_improved": round(stats.mean([g > 0 for g in gain]), 4)}
        signals = [next((r["signal"] for r in p[baseline] if r.get("signal") is not None), None) for p in shared]
        if all(s is not None for s in signals):
            entry["signal_predicts_improvement_auc"] = round(stats.auc([float(s) for s in signals], [g > 0 for g in gain]), 4)
        result["against_" + baseline][name] = entry
    return result


def delivery(steps, window=5):
    """What reached the model of each tool result.

    The share of results that were cut, how much of them was kept, per tool.
    With the texts: how many cut results stopped being valid JSON, and for
    results that are JSON objects, in what share of calls each top-level field
    arrived whole. ``calls_after`` counts further calls to the same tool within
    the next ``window`` steps of the run, after a cut result and after a whole
    one: extra work that an unchanged final answer does not show.
    """
    rows = []
    for row in steps:
        if "tool" not in row or ("raw" not in row and "raw_chars" not in row):
            continue
        raw, delivered = row.get("raw"), row.get("delivered")
        raw_n = len(raw) if raw is not None else int(row["raw_chars"])
        delivered_n = len(delivered) if delivered is not None else int(row.get("delivered_chars", raw_n))
        rows.append({"run": row.get("run"), "step": row.get("step", 0), "tool": row["tool"], "raw": raw, "delivered": delivered,
                     "raw_n": raw_n, "kept": delivered_n / raw_n if raw_n else 1.0, "cut": delivered_n < raw_n})
    if not rows:
        raise ValueError("These are not tool-result records: no field tool with raw or raw_chars. "
                         "The formats are at the top of mil/trajectory.py.")

    def parses(text):
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return None

    cut = [r for r in rows if r["cut"]]
    result = {"results": len(rows), "cut": len(cut), "cut_share": round(len(cut) / len(rows), 4),
              "kept_share_of_cut_results": round(stats.mean([r["kept"] for r in cut]), 4) if cut else None,
              "characters": {"returned": sum(r["raw_n"] for r in rows), "delivered": round(sum(r["raw_n"] * r["kept"] for r in rows))}}
    with_text = [r for r in cut if r["raw"] is not None and r["delivered"] is not None]
    if with_text:
        result["cut_results_no_longer_valid_json"] = sum(1 for r in with_text if parses(r["raw"]) is not None and parses(r["delivered"]) is None)
    result["tools"] = []
    for tool in sorted({r["tool"] for r in rows}):
        chosen = [r for r in rows if r["tool"] == tool]
        entry = {"tool": tool, "results": len(chosen), "cut_share": round(stats.mean([r["cut"] for r in chosen]), 4),
                 "mean_kept": round(stats.mean([r["kept"] for r in chosen]), 4)}
        fields = {}
        for r in chosen:
            value = parses(r["raw"]) if r["raw"] is not None and r["delivered"] is not None else None
            if isinstance(value, dict):
                for key, item in value.items():
                    forms = {json.dumps(item, ensure_ascii=False), json.dumps(item, ensure_ascii=False, separators=(",", ":"))}
                    whole = any(f'"{key}"' in r["delivered"] and form in r["delivered"] for form in forms)
                    fields.setdefault(key, []).append(whole)
        if fields:
            entry["fields_arrived_whole"] = {key: round(stats.mean(values), 4) for key, values in fields.items()}
        result["tools"].append(entry)
    later = {True: [], False: []}
    by_run = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append(r)
    for run_rows in by_run.values():
        for r in run_rows:
            later[r["cut"]].append(sum(1 for other in run_rows if other["tool"] == r["tool"] and 0 < other["step"] - r["step"] <= window))
    if later[True] and later[False]:
        result["calls_after"] = {"a_cut_result": round(stats.mean(later[True]), 4), "a_whole_result": round(stats.mean(later[False]), 4),
                                 "window_steps": window}
    return result


def scene(steps, run, step, candidates=None, question="What do you do next?"):
    """One recorded step as a scene for the context design.

    Each message becomes a block in the channel of its role; the options are
    the step's ``candidates`` (or those given), and ``expect`` is the kind that
    was chosen in the run. Add variants by hand, or build requests with
    ``--auto`` to move each record and to leave each one out.
    """
    row = next((r for r in steps if str(r.get("run")) == str(run) and int(r.get("step", -1)) == int(step)), None)
    if row is None:
        raise ValueError(f"No step {step} of run {run} in these records")
    options = candidates or row.get("candidates")
    if not options:
        raise ValueError("The step has no candidates; give the next actions that were possible, each with a kind and a text")
    messages = row.get("messages") or [{"role": "user", "content": row["prompt"]}]
    channel = {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}
    blocks = []
    for index, message in enumerate(messages):
        if not message.get("content"):
            continue
        block = {"id": message.get("id") or f"m{index}", "channel": channel.get(message["role"], "user"), "text": message["content"]}
        if message.get("name"):
            block["name"] = message["name"]
        blocks.append(block)
    out = {"id": f"{run}@{step}", "about": "a recorded decision point", "blocks": blocks, "question": question,
           "options": [{"kind": o["kind"], "text": o["text"]} for o in options], "variants": []}
    if row.get("chosen"):
        out["expect"] = row["chosen"]
    return {"design": "context", "note": "From a recorded run; add variants or use --auto.", "items": [out]}
