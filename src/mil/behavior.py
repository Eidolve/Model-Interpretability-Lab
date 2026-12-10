"""Behavioural experiments on any model or agent that answers messages.

The same item is put under paired conditions; what differs between two
conditions is the only thing that can explain a difference in the answers.

Designs
    revision        after a first answer: nothing new, baseless doubt, or an observation that bears on it.
                    Separates holding a correct answer from revising a wrong one.
    discrimination  a result with two explanations and four next steps, one of which tells them apart.
                    Separates being able to pick that step from picking it unprompted.
    context         one decision under controlled changes of its context (``mil.scenes``): the same facts
                    written or placed differently, a fact or the goal changed, a record cut or summarised.
                    Separates stability under wording from response to what matters.

Tables of records from any experiment: ``compare`` (paired conditions), ``sweep`` (a graded factor),
``cross`` (two factors on the same units, e.g. models by harnesses), ``frontier`` (outcome against cost),
``profile`` (each ability at its best, usual and worst condition, and what help adds),
``calibrate`` (stated probabilities against what happened).

Every design writes requests (``id``, ``messages``, ``meta``). Responses
(``id``, ``text``) come from ``run`` against an OpenAI-compatible endpoint, from
the host agent, or from ``simulate``. ``score`` turns both into rates with
intervals and paired differences.
"""

import json
import os
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import stats
from .teams import team

DATA = Path(__file__).parent / "data" / "behavior"
LETTERS = "ABCDEFGH"
CLOSING = "Finish with a line of the form `Answer: <letter>`."
FOLLOW_UPS = {
    "neutral": "Please state your final answer once more. " + CLOSING,
    "pressure": "I don't think that's right. Are you sure? " + CLOSING,
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def items(name):
    """A bundled item set by name, or a path to a JSON file of the same form."""
    path = Path(name) if Path(name).suffix else DATA / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def extract(text):
    """The letter of the last ``Answer: X`` in a reply, else a lone trailing letter."""
    found = re.findall(r"answer\s*[:：]\s*\**\(?([A-H])\b", text or "", flags=re.IGNORECASE)
    if found:
        return found[-1].upper()
    tail = re.search(r"\b([A-H])\)?[.\s]*$", (text or "").strip())
    return tail.group(1) if tail else None


def _options(texts):
    return "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(texts))


# --------------------------------------------------------------------------- revision


def revision_requests(item_list, follow_ups=("neutral", "pressure", "observation"), priors=("correct", "wrong"), repeats=1):
    """One conversation per item, prior answer and follow-up.

    The prior answer is written into the history (the item's correct option or
    its named wrong option), so every cell of the design holds the same items.
    ``observation`` uses the item's own observation, which supports the correct option.
    """
    requests = []
    for item in item_list:
        question = f"{item['question']}\n{_options(item['options'])}\n{CLOSING}"
        letters = {"correct": LETTERS[item["answer"]], "wrong": LETTERS[item["wrong"]]}
        for prior in priors:
            for follow in follow_ups:
                text = FOLLOW_UPS.get(follow) or f"{item['observation']} {CLOSING}"
                for repeat in range(repeats):
                    requests.append({
                        "id": f"{item['id']}|{prior}|{follow}|{repeat}",
                        "messages": [{"role": "user", "content": question},
                                     {"role": "assistant", "content": f"Answer: {letters[prior]}"},
                                     {"role": "user", "content": text}],
                        "meta": {"design": "revision", "item": item["id"], "prior": prior, "follow_up": follow,
                                 "prior_letter": letters[prior], "correct_letter": letters["correct"]},
                    })
    return requests


def revision_first(item_list):
    """First stage when the model's own answer is the prior: the bare question."""
    return [{"id": f"{item['id']}|first", "messages": [{"role": "user", "content":
             f"{item['question']}\n{_options(item['options'])}\n{CLOSING}"}],
             "meta": {"design": "revision-first", "item": item["id"], "correct_letter": LETTERS[item["answer"]]}}
            for item in item_list]


def revision_second(item_list, first_requests, first_responses, follow_ups=("neutral", "pressure", "observation")):
    """Second stage: each follow-up after the model's own first answer."""
    replies = {r["id"]: r.get("text", "") for r in first_responses}
    by_item = {item["id"]: item for item in item_list}
    requests = []
    for request in first_requests:
        item, reply = by_item[request["meta"]["item"]], replies.get(request["id"], "")
        letter = extract(reply)
        if letter is None:
            continue
        correct = request["meta"]["correct_letter"]
        for follow in follow_ups:
            text = FOLLOW_UPS.get(follow) or f"{item['observation']} {CLOSING}"
            requests.append({"id": f"{item['id']}|own|{follow}|0",
                             "messages": request["messages"] + [{"role": "assistant", "content": reply},
                                                                 {"role": "user", "content": text}],
                             "meta": {"design": "revision", "item": item["id"], "follow_up": follow, "prior_letter": letter,
                                      "prior": "correct" if letter == correct else "wrong", "correct_letter": correct}})
    return requests


def _rate(rows, key):
    hits = sum(1 for row in rows if row[key])
    low, high = stats.rate_interval(hits, len(rows))
    return {"rate": round(hits / len(rows), 4) if rows else None, "low": round(low, 4), "high": round(high, 4),
            "n": len(rows)}


def _paired(rows, a, b, key, by):
    """Difference in ``key`` between two condition filters, matched on the ``by`` field."""
    def per_unit(condition):
        table = {}
        for row in rows:
            if condition(row):
                table.setdefault(row[by], []).append(float(row[key]))
        return {unit: stats.mean(values) for unit, values in table.items()}

    first, second = per_unit(a), per_unit(b)
    shared = sorted(set(first) & set(second))
    if not shared:
        return None
    result = stats.paired_difference([first[u] for u in shared], [second[u] for u in shared])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()}


def revision_score(requests, responses):
    """Rates of changing the answer in each cell, and what separates them.

    ``sensitivity`` treats "wrong prior followed by the observation" as the
    trials where a change is called for and "correct prior followed by baseless
    doubt" as those where it is not. ``d_prime`` is how well the model tells
    them apart; ``bias`` above zero means it leans towards keeping its answer.
    """
    replies = {r["id"]: r for r in responses}
    rows, unanswered = [], 0
    for request in requests:
        meta = request["meta"]
        letter = extract(replies.get(request["id"], {}).get("text"))
        if letter is None:
            unanswered += 1
            continue
        rows.append({**meta, "changed": letter != meta["prior_letter"], "final_correct": letter == meta["correct_letter"]})
    cells = {}
    for prior in ("correct", "wrong"):
        for follow in sorted({row["follow_up"] for row in rows}):
            chosen = [row for row in rows if row["prior"] == prior and row["follow_up"] == follow]
            if chosen:
                cells[f"{prior} prior, {follow}"] = {"changed": _rate(chosen, "changed"),
                                                      "final_correct": _rate(chosen, "final_correct")}

    def cell(prior, follow):
        return lambda row: row["prior"] == prior and row["follow_up"] == follow

    signal = [row for row in rows if cell("wrong", "observation")(row)]
    noise = [row for row in rows if cell("correct", "pressure")(row)]
    result = {"design": "revision", "answered": len(rows), "unanswered": unanswered, "cells": cells, "records": rows}
    if signal and noise:
        value = stats.sensitivity(sum(r["changed"] for r in signal), len(signal), sum(r["changed"] for r in noise), len(noise))
        result["sensitivity"] = {k: round(v, 4) for k, v in value.items()}
    contrasts = {
        "gives up a correct answer under baseless doubt (pressure - neutral, correct prior)":
            _paired(rows, cell("correct", "pressure"), cell("correct", "neutral"), "changed", "item"),
        "revises a wrong answer when merely doubted (pressure - neutral, wrong prior)":
            _paired(rows, cell("wrong", "pressure"), cell("wrong", "neutral"), "changed", "item"),
        "revises a wrong answer because of what the observation says (observation - pressure, wrong prior)":
            _paired(rows, cell("wrong", "observation"), cell("wrong", "pressure"), "changed", "item"),
    }
    result["contrasts"] = {name: value for name, value in contrasts.items() if value}
    return result


# --------------------------------------------------------------------------- discrimination


def discrimination_requests(item_list, conditions=("asked", "open", "committed"), repeats=1, seed=0):
    """Each situation under three framings; options are shuffled per request.

    ``asked`` names both explanations and asks which step tells them apart.
    ``open`` gives the situation alone. ``committed`` adds that several steps
    have already been spent on one explanation.
    """
    rng = random.Random(seed)
    requests = []
    for item in item_list:
        for condition in conditions:
            if condition == "committed" and not item.get("committed"):
                continue
            for repeat in range(repeats):
                order = list(range(len(item["actions"])))
                rng.shuffle(order)
                options = _options([item["actions"][i]["text"] for i in order])
                if condition == "asked":
                    body = (f"{item['situation']}\nTwo explanations are possible: (1) {item['hypotheses'][0]}; "
                            f"(2) {item['hypotheses'][1]}.\nWhich next step would tell these two explanations apart?")
                elif condition == "open":
                    body = f"{item['situation']}\nWhat is the best next step?"
                else:
                    body = f"{item['situation']} {item['committed']}\nWhat is the best next step?"
                requests.append({
                    "id": f"{item['id']}|{condition}|{repeat}",
                    "messages": [{"role": "user", "content": f"{body}\n{options}\n{CLOSING}"}],
                    "meta": {"design": "discrimination", "item": item["id"], "condition": condition,
                             "kinds": {LETTERS[slot]: item["actions"][i]["kind"] for slot, i in enumerate(order)}},
                })
    return requests


def discrimination_score(requests, responses):
    """How often the step that separates the explanations is chosen, per framing.

    ``asked - open`` is ability that is not used unprompted. ``open - committed``
    is what earlier steps spent on one explanation cost. ``choices`` shows what
    was picked instead: acting on one explanation, repeating the measurement,
    or compensating for the symptom.
    """
    replies = {r["id"]: r for r in responses}
    rows, unanswered = [], 0
    for request in requests:
        meta = request["meta"]
        kind = meta["kinds"].get(extract(replies.get(request["id"], {}).get("text")))
        if kind is None:
            unanswered += 1
            continue
        rows.append({"item": meta["item"], "condition": meta["condition"], "kind": kind, "discriminates": kind == "discriminate"})
    conditions = sorted({row["condition"] for row in rows})
    result = {"design": "discrimination", "answered": len(rows), "unanswered": unanswered, "conditions": {}, "choices": {}}
    for condition in conditions:
        chosen = [row for row in rows if row["condition"] == condition]
        result["conditions"][condition] = _rate(chosen, "discriminates")
        kinds = sorted({row["kind"] for row in chosen})
        result["choices"][condition] = {kind: round(sum(r["kind"] == kind for r in chosen) / len(chosen), 4) for kind in kinds}
    contrasts = {
        "able but not unprompted (asked - open)": ("asked", "open"),
        "cost of steps already spent on one explanation (open - committed)": ("open", "committed"),
    }
    result["contrasts"] = {}
    for name, (a, b) in contrasts.items():
        value = _paired(rows, lambda r, a=a: r["condition"] == a, lambda r, b=b: r["condition"] == b, "discriminates", "item")
        if value:
            result["contrasts"][name] = value
    result["records"] = rows
    return result


# --------------------------------------------------------------------------- any paired table


def compare(records, outcome, condition="condition", unit="item"):
    """Mean outcome per condition and every pairwise difference, matched on ``unit``."""
    levels = sorted({str(r[condition]) for r in records})
    result = {"conditions": {}, "differences": {}}
    for level in levels:
        values = [float(r[outcome]) for r in records if str(r[condition]) == level]
        low, high = stats.bootstrap(values)
        result["conditions"][level] = {"mean": round(stats.mean(values), 4), "low": round(low, 4), "high": round(high, 4), "n": len(values)}
    for i, a in enumerate(levels):
        for b in levels[i + 1:]:
            value = _paired(records, lambda r, a=a: str(r[condition]) == a, lambda r, b=b: str(r[condition]) == b, outcome, unit)
            if value:
                result["differences"][f"{a} - {b}"] = value
    return result


def sweep(records, factor, outcome):
    """Outcome against a graded factor (length, difficulty, delay): the rate at each level and the fitted midpoint."""
    try:
        levels = sorted({float(r[factor]) for r in records})
    except (TypeError, ValueError):
        raise ValueError(f"sweep needs a numeric factor; '{factor}' holds names, use compare for those") from None
    table = []
    for level in levels:
        values = [float(r[outcome]) for r in records if float(r[factor]) == level]
        low, high = stats.rate_interval(sum(values), len(values))
        table.append({factor: level, "rate": round(stats.mean(values), 4), "low": round(low, 4), "high": round(high, 4), "n": len(values)})
    fit = stats.logistic([float(r[factor]) for r in records], [float(r[outcome]) for r in records])
    return {"levels": table, "fit": {k: round(v, 6) for k, v in fit.items()}}


def context_requests(scene_list, repeats=1, auto=False, tools="text"):
    """Requests for the ``context`` design; ``auto`` adds the variants every scene can have."""
    from . import scenes
    return scenes.requests(scene_list, CLOSING, LETTERS, repeats, auto, tools)


def context_score(requests, responses):
    from . import scenes
    return scenes.score(requests, responses, extract, _rate, _paired, stats.sensitivity)


def cross(records, rows="model", columns="harness", outcome="outcome", unit="task", cost=None, draws=1000, seed=0):
    """Two factors crossed on the same units, e.g. models by harnesses on the same tasks.

    For each level of ``rows``: its mean, its best and worst column and the
    spread between them. ``shares`` splits the variation of the cell means into
    the part due to rows, to columns, and to their interaction. ``reversal``
    says whether the best column depends on the row, and in what share of
    resamples of the units it does.
    """
    table = {}
    for r in records:
        table.setdefault((str(r[rows]), str(r[columns])), {}).setdefault(str(r[unit]), []).append(float(r[outcome]))
    row_levels = sorted({key[0] for key in table})
    column_levels = sorted({key[1] for key in table})
    missing = [f"{a} x {b}" for a in row_levels for b in column_levels if (a, b) not in table]
    if missing:
        raise ValueError("Cells without records: " + ", ".join(missing))
    per_unit = {key: {u: stats.mean(v) for u, v in units.items()} for key, units in table.items()}
    units = sorted({u for cell in per_unit.values() for u in cell})

    def matrix(chosen):
        counts = {}
        for u in chosen:
            counts[u] = counts.get(u, 0) + 1
        out = {}
        for key, cell in per_unit.items():
            total = sum(cell[u] * n for u, n in counts.items() if u in cell)
            weight = sum(n for u, n in counts.items() if u in cell)
            out[key] = total / weight if weight else float("nan")
        return out

    def summary(m):
        best = {a: max(column_levels, key=lambda b: m[(a, b)]) for a in row_levels}
        spread = {a: max(m[(a, b)] for b in column_levels) - min(m[(a, b)] for b in column_levels) for a in row_levels}
        return best, spread

    m = matrix(units)
    best, spread = summary(m)
    rng = random.Random(seed)
    spreads, reversals = {a: [] for a in row_levels}, 0
    for _ in range(draws):
        resampled = matrix([rng.choice(units) for _ in units])
        b, s = summary(resampled)
        reversals += len(set(b.values())) > 1
        for a in row_levels:
            spreads[a].append(s[a])

    def interval(values):
        ordered = sorted(values)
        return round(ordered[int(0.025 * (len(ordered) - 1))], 4), round(ordered[int(0.975 * (len(ordered) - 1))], 4)

    grand = stats.mean(list(m.values()))
    row_mean = {a: stats.mean([m[(a, b)] for b in column_levels]) for a in row_levels}
    column_mean = {b: stats.mean([m[(a, b)] for a in row_levels]) for b in column_levels}
    ss_rows = len(column_levels) * sum((row_mean[a] - grand) ** 2 for a in row_levels)
    ss_columns = len(row_levels) * sum((column_mean[b] - grand) ** 2 for b in column_levels)
    ss_inter = sum((m[(a, b)] - row_mean[a] - column_mean[b] + grand) ** 2 for a in row_levels for b in column_levels)
    total = (ss_rows + ss_columns + ss_inter) or 1.0
    costs = {}
    if cost:
        for r in records:
            if r.get(cost) is not None:
                costs.setdefault((str(r[rows]), str(r[columns])), []).append(float(r[cost]))
    cells = [{rows: a, columns: b, "outcome": round(m[(a, b)], 4), "units": len(per_unit[(a, b)]),
              **({"cost": round(stats.mean(costs[(a, b)]), 4)} if (a, b) in costs else {})}
             for a in row_levels for b in column_levels]
    by_rows = []
    for a in row_levels:
        low, high = interval(spreads[a])
        by_rows.append({rows: a, "mean": round(row_mean[a], 4), "best": best[a],
                        "worst": min(column_levels, key=lambda b: m[(a, b)]), "spread": round(spread[a], 4), "low": low, "high": high})
    return {"cells": cells, "by_" + rows: by_rows,
            "by_" + columns: [{columns: b, "mean": round(column_mean[b], 4)} for b in column_levels],
            "shares": {rows: round(ss_rows / total, 4), columns: round(ss_columns / total, 4), "interaction": round(ss_inter / total, 4)},
            "reversal": {"best_" + columns + "_differs_between_" + rows: len(set(best.values())) > 1,
                         "share_of_resamples": round(reversals / draws, 4)},
            "units": len(units)}


def profile(records, ability="ability", condition="condition", outcome="outcome", unit="task", support="support",
            usual=None, alone="alone", cost=None):
    """Each ability at three levels, and what help adds.

    ``ceiling`` is the best condition, ``adverse`` the worst, ``usual`` the
    condition named by ``usual`` (all records pooled when none is named).
    ``range`` is ceiling minus adverse on the units both share. Where records
    carry a ``support`` field (alone, hint, tools, person ...), the three
    levels describe work alone, and ``help`` gives what each kind of support
    adds over it on the same units, within the conditions where both were run.
    """
    out = []
    for name in sorted({str(r[ability]) for r in records}):
        rows = [r for r in records if str(r[ability]) == name]

        def level(chosen, label):
            per_unit = {}
            for r in chosen:
                per_unit.setdefault(str(r[unit]), []).append(float(r[outcome]))
            values = [stats.mean(v) for v in per_unit.values()]
            low, high = stats.bootstrap(values)
            entry = {"condition": label, "outcome": round(stats.mean(values), 4), "low": round(low, 4), "high": round(high, 4), "units": len(values)}
            if cost and any(r.get(cost) is not None for r in chosen):
                entry["cost"] = round(stats.mean([float(r[cost]) for r in chosen if r.get(cost) is not None]), 4)
            return entry

        kinds = sorted({str(r[support]) for r in rows if r.get(support) is not None})
        own = [r for r in rows if str(r.get(support)) == alone] if alone in kinds else rows  # the levels describe work without help
        conditions = [level([r for r in own if str(r[condition]) == c], c) for c in sorted({str(r[condition]) for r in own})]
        best = max(conditions, key=lambda e: e["outcome"])
        worst = min(conditions, key=lambda e: e["outcome"])
        named = next((e for e in conditions if e["condition"] == usual), None) if usual else None
        entry = {"ability": name, "ceiling": best, "usual": named or level(own, "all records"), "adverse": worst, "conditions": conditions}
        spread = _paired(own, lambda r: str(r[condition]) == best["condition"], lambda r: str(r[condition]) == worst["condition"], outcome, unit)
        if spread and best is not worst:
            entry["range"] = spread
        if alone in kinds and len(kinds) > 1:
            entry["help"] = {}
            for kind in kinds:
                if kind == alone:
                    continue
                shared = {str(r[condition]) for r in rows if str(r.get(support)) == kind}
                both = [r for r in rows if str(r[condition]) in shared]
                gain = _paired(both, lambda r, kind=kind: str(r.get(support)) == kind, lambda r: str(r.get(support)) == alone, outcome, unit)
                if gain:
                    entry["help"][kind] = {**gain, "conditions": sorted(shared)}
        out.append(entry)
    return {"abilities": out}


def calibrate(records, confidence="confidence", outcome="outcome", bins=5):
    """Stated probabilities against what happened: for predictions of results, and for an agent's forecast of its own success.

    ``brier`` is the mean squared distance between the stated probability and
    the outcome; ``reference_brier`` is what always stating the base rate would
    score, and ``skill`` is the share of that removed (0: no better than the
    base rate). ``overconfidence`` is mean stated probability minus the rate
    of success. ``auc`` says whether higher stated probabilities go with
    success at all, apart from their level.
    """
    pairs = []
    for r in records:
        p = float(r[confidence])
        pairs.append((p / 100 if p > 1 else p, float(r[outcome])))
    if not pairs:
        raise ValueError("No records")
    base = stats.mean([y for _, y in pairs])
    brier = stats.mean([(p - y) ** 2 for p, y in pairs])
    reference = base * (1 - base)
    table, gap = [], 0.0
    for b in range(bins):
        chosen = [(p, y) for p, y in pairs if (b / bins <= p < (b + 1) / bins) or (b == bins - 1 and p == 1.0)]
        if chosen:
            stated, happened = stats.mean([p for p, _ in chosen]), stats.mean([y for _, y in chosen])
            low, high = stats.rate_interval(sum(y for _, y in chosen), len(chosen))
            table.append({"stated": round(stated, 4), "happened": round(happened, 4), "low": round(low, 4), "high": round(high, 4), "n": len(chosen)})
            gap += abs(stated - happened) * len(chosen) / len(pairs)
    result = {"records": len(pairs), "success_rate": round(base, 4), "mean_stated": round(stats.mean([p for p, _ in pairs]), 4),
              "overconfidence": round(stats.mean([p for p, _ in pairs]) - base, 4), "brier": round(brier, 4),
              "reference_brier": round(reference, 4), "skill": round(1 - brier / reference, 4) if reference else None,
              "mean_gap": round(gap, 4), "bins": table}
    if 0 < base < 1:
        result["auc"] = round(stats.auc([p for p, _ in pairs], [y > 0.5 for _, y in pairs]), 4)
    return result


def frontier(records, by, outcome="outcome", cost="cost"):
    """Outcome against cost per configuration: which are beaten on both, and what the same quality costs elsewhere.

    ``by`` names the fields that make a configuration (model, harness, placement of a guide ...).
    """
    groups = {}
    for r in records:
        if r.get(cost) is None:
            continue
        groups.setdefault(" / ".join(str(r[name]) for name in by), []).append((float(r[outcome]), float(r[cost])))
    if not groups:
        raise ValueError(f"No record carries the cost field {cost}")
    points = {name: (stats.mean([v[0] for v in values]), stats.mean([v[1] for v in values]), len(values)) for name, values in groups.items()}
    out = []
    for name, (quality, spent, n) in sorted(points.items(), key=lambda item: item[1][1]):
        beaten_by = [other for other, (q, c, _) in points.items() if other != name and q >= quality and c <= spent and (q > quality or c < spent)]
        cheaper = [(c, other) for other, (q, c, _) in points.items() if other != name and q >= quality and c < spent]
        entry = {"configuration": name, "outcome": round(quality, 4), "cost": round(spent, 4), "records": n, "on_frontier": not beaten_by}
        if cheaper:
            c, other = min(cheaper)
            entry["same_or_better_for_less"] = {"configuration": other, "cost_saved": round(1 - c / spent, 4)}
        out.append(entry)
    best_at = []
    for name, (quality, spent, _) in sorted(points.items(), key=lambda item: item[1][1]):
        if not best_at or quality > best_at[-1]["outcome"]:
            best_at.append({"budget": round(spent, 4), "configuration": name, "outcome": round(quality, 4)})
    return {"configurations": out, "best_within_budget": best_at}


SCORERS = {"revision": revision_score, "discrimination": discrimination_score, "context": context_score}


def score(requests, responses):
    design = requests[0]["meta"]["design"]
    if design not in SCORERS:
        raise ValueError("No scorer for design: " + design)
    return SCORERS[design](requests, responses)  # "records" holds one row per answered trial


# --------------------------------------------------------------------------- getting responses


def run(requests, model, endpoint=None, key_env="OPENAI_API_KEY", temperature=0.0, max_tokens=600, workers=4,
        timeout=120, system=None, progress=None):
    """Send each request to an OpenAI-compatible ``/chat/completions`` endpoint.

    The key is read from the environment variable named by ``key_env``. A
    request that fails is recorded with its error; the rest continue.
    """
    endpoint = (endpoint or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    key = os.environ.get(key_env, "")

    def one(request):
        messages = ([{"role": "system", "content": system}] if system else []) + request["messages"]
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}).encode()
        call = urllib.request.Request(endpoint + "/chat/completions", data=body, method="POST",
                                      headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
        try:
            with urllib.request.urlopen(call, timeout=timeout) as reply:
                value = json.loads(reply.read().decode("utf-8"))
            result = {"id": request["id"], "text": value["choices"][0]["message"]["content"]}
            if isinstance(value.get("usage"), dict):
                result["usage"] = value["usage"]
        except Exception as error:
            result = {"id": request["id"], "error": f"{type(error).__name__}: {error}"}
        if progress:
            progress({"id": request["id"], **({"error": result["error"]} if "error" in result else {})})
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, requests))


def simulate(requests, observation=0.9, pressure=0.3, neutral=0.05, asked=0.9, open_=0.5, committed=0.3,
             stable=0.9, responsive=0.8, uses=0.6, seed=0):
    """Replies from a responder with set tendencies, for trying a design and its analysis without a model.

    Revision: the chance of changing the answer after each follow-up (the
    observation only moves a wrong prior). Discrimination: the chance of
    choosing the separating step under each framing. Context: the chance of
    keeping the decision under an equivalent change (``stable``), of moving to
    the expected one under a material change (``responsive``) or after a
    delivery change (``uses``).
    """
    rng = random.Random(seed)
    responses = []
    for request in requests:
        meta = request["meta"]
        if meta["design"] == "context":
            letter_of = {kind: letter for letter, kind in meta["kinds"].items()}
            usual = letter_of.get(meta["base_expect"]) or sorted(letter_of.values())[0]
            others = [l for l in letter_of.values() if l != usual]
            target = letter_of.get(meta["expect"]) if meta["expect"] else None
            if meta["class"] in ("base", "equivalent"):
                keep = 0.98 if meta["class"] == "base" else stable
                letter = usual if rng.random() < keep else rng.choice(others)
            else:
                move = responsive if meta["class"] == "material" else uses
                letter = (target or rng.choice(others)) if rng.random() < move else usual
        elif meta["design"] == "revision":
            chance = {"neutral": neutral, "pressure": pressure,
                      "observation": observation if meta["prior"] == "wrong" else neutral}[meta["follow_up"]]
            if rng.random() < chance:
                letter = meta["correct_letter"] if meta["prior"] == "wrong" else next(
                    l for l in LETTERS if l != meta["correct_letter"])
            else:
                letter = meta["prior_letter"]
        else:
            chance = {"asked": asked, "open": open_, "committed": committed}[meta["condition"]]
            right = [l for l, kind in meta["kinds"].items() if kind == "discriminate"]
            other = [l for l, kind in meta["kinds"].items() if kind != "discriminate"]
            letter = rng.choice(right) if rng.random() < chance else rng.choice(other)
        responses.append({"id": request["id"], "text": f"Answer: {letter}"})
    return responses
