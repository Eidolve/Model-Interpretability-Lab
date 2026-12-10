"""Task-paired comparisons of members, their combined answers and a team.

Classification needs actual answer labels, or an explicit binary task. General
scores belong in ``behavior.compare`` and ``behavior.frontier``.
"""

import json
import math
from collections import Counter

from . import stats


def _number(value, field):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _label(value):
    if not isinstance(value, (str, int, float, bool)) or value is None:
        raise ValueError("prediction and target must be scalar answer labels")
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _half(value):
    return 1.0 if value > 0 else 0.5 if value == 0 else 0.0


def team(records, task="task", member="member", outcome="outcome", score=None,
         arrangement=None, cost=None, draws=2000, seed=0, *, prediction=None,
         target=None, binary=False, baseline="vote"):
    """Compare one fixed set of members on matched tasks.

    Supply prediction/target fields for label voting, or binary=True for
    correctness-only records of a two-answer task. A binary score is a signed
    margin toward the correct answer, not a member's stated confidence.
    ``team`` rows contain either one final answer without a member field or one
    answer per member. Costs on those rows cover the entire team run.
    """
    if bool(prediction) != bool(target):
        raise ValueError("prediction and target must be supplied together")
    if not prediction and not binary:
        raise ValueError("Supply prediction and target, or binary=True for a two-answer task")
    if prediction and binary:
        raise ValueError("Use prediction/target or binary=True, not both")
    if score and not binary:
        raise ValueError("score requires binary=True and a margin toward the correct answer")
    if draws < 1:
        raise ValueError("draws must be positive")

    kinds = {"single": {}, "independent": {}, "team": {}}
    targets = {}
    for row in records:
        kind = str(row[arrangement]) if arrangement else "independent"
        if kind not in kinds:
            raise ValueError(f"arrangement is single, independent or team; found {kind}")
        t = str(row[task])
        m = str(row[member]) if row.get(member) is not None else None
        if kind == "independent" and m is None:
            raise ValueError(f"Independent answer on task {t} needs a member")
        entries = kinds[kind].setdefault(t, {})
        if m in entries:
            raise ValueError(f"Duplicate {kind} answer for task {t}, member {m}; use a distinct task ID per trial")
        answer = {}
        if prediction and (prediction in row or target in row):
            if prediction not in row or target not in row:
                raise ValueError(f"Task {t} needs both prediction and target")
            answer["label"], truth = _label(row[prediction]), _label(row[target])
            if t in targets and targets[t] != truth:
                raise ValueError(f"Conflicting targets on task {t}")
            targets[t] = truth
            right = float(answer["label"] == truth)
            if outcome in row and _number(row[outcome], outcome) != right:
                raise ValueError(f"Outcome disagrees with prediction and target on task {t}")
        else:
            if prediction and (kind == "independent" or (kind == "team" and m is not None)):
                raise ValueError(f"Member answer on task {t} needs prediction and target")
            right = _number(row[outcome], outcome)
        if right not in (0.0, 1.0):
            raise ValueError("team outcomes must be 0 or 1; use compare/frontier for continuous outcomes")
        answer["right"] = right
        if score and kind == "independent":
            answer["score"] = _number(row[score], score)
        if cost:
            if row.get(cost) is None:
                raise ValueError(f"Missing cost {cost} on task {t}; record measured cost, including zero")
            answer["cost"] = _number(row[cost], cost)
            if answer["cost"] < 0:
                raise ValueError("cost must be nonnegative")
        entries[m] = answer

    alone = kinds["independent"]
    names = sorted({m for rows in alone.values() for m in rows})
    if len(names) < 2:
        raise ValueError("A team table needs at least two members answering the same tasks")
    members = set(names)
    tasks = sorted(t for t, rows in alone.items() if set(rows) == members)
    if not tasks:
        raise ValueError("No task was answered by every member")
    for t, rows in kinds["single"].items():
        if len(rows) != 1:
            raise ValueError(f"single needs one answer on task {t}; use a distinct task ID per trial")
    for t, rows in kinds["team"].items():
        if None in rows and len(rows) != 1:
            raise ValueError(f"Task {t} mixes a final team answer with member answers")
        if set(rows) - members - {None}:
            raise ValueError(f"Task {t} has team members absent from the independent arrangement")

    def vote(rows, t):
        if not prediction:
            return _half(sum(r["right"] for r in rows.values()) - len(rows) / 2)
        counts = Counter(r["label"] for r in rows.values())
        winners = [label for label, count in counts.items() if count == max(counts.values())]
        return 1.0 / len(winners) if targets[t] in winners else 0.0

    right = {t: {m: alone[t][m]["right"] for m in names} for t in tasks}
    rates = {m: stats.mean(right[t][m] for t in tasks) for m in names}
    best = max(names, key=rates.get)
    one = {t: stats.mean(right[t].values()) for t in tasks}
    vote_name = "plurality" if prediction else "majority"
    joinings = {vote_name: {t: vote(alone[t], t) for t in tasks}}
    if score:
        joinings["summed_score"] = {t: _half(sum(r["score"] for r in alone[t].values())) for t in tasks}
    halves = [tasks[0::2], tasks[1::2]]
    folds = []
    if all(halves):
        followed = {}
        for mine, other in (halves, halves[::-1]):
            leader = max(names, key=lambda m: stats.mean(right[t][m] for t in other))
            followed.update({t: right[t][leader] for t in mine})
            folds.append({"select_on": other, "evaluate_on": mine, "member": leader})
        joinings["best_on_other_tasks"] = followed
    baseline = vote_name if baseline == "vote" else baseline
    if baseline not in joinings:
        raise ValueError("baseline must be an available joining: " + ", ".join(joinings))

    def difference(a, b, shared):
        return stats.paired_difference([a[t] for t in shared], [b[t] for t in shared], draws, seed=seed)

    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    all_tasks = set().union(*(set(by_task) for by_task in kinds.values()))
    result = {
        "tasks": len(tasks), "members": [{"member": m, "rate": round(rates[m], 4)} for m in names],
        "coverage": {"total_tasks": len(all_tasks), "complete_independent_tasks": tasks,
                     "excluded_from_independent": sorted(all_tasks - set(tasks))},
        "one_member": round(stats.mean(one.values()), 4),
        "best_member": {"member": best, "rate": round(rates[best], 4), "selected_on": "these same tasks"},
        "joined": {rule: {"rate": round(stats.mean(values.values()), 4),
                          "against_one_member": difference(values, one, tasks),
                          "against_best_member": difference(values, {t: right[t][best] for t in tasks}, tasks)}
                   for rule, values in joinings.items()},
        "selection_folds": folds,
        "any_member_right": round(stats.mean(max(right[t].values()) for t in tasks), 4),
        "wrong_together": {
            "observed": round(stats.mean(stats.mean((1 - right[t][a]) * (1 - right[t][b]) for t in tasks) for a, b in pairs), 4),
            "if_errors_were_independent": round(stats.mean((1 - rates[a]) * (1 - rates[b]) for a, b in pairs), 4)},
        "comparison": {"baseline": baseline, "unit": "task", "ties": "uniform choice among tied answers",
                       "intervals": "task bootstrap; member selections are held fixed",
                       "interpretation": "Paired contrasts; attributing a change to exchange requires matched tasks, members, information, budget and joining rule."}}

    values = {"independent": joinings[baseline]}
    for kind in ("team", "single"):
        values[kind] = {}
        for t in tasks:
            rows = kinds[kind].get(t, {})
            if not rows:
                continue
            if kind == "single" or set(rows) == {None}:
                values[kind][t] = next(iter(rows.values()))["right"]
            elif set(rows) == members:
                values[kind][t] = vote(rows, t)
        if kinds[kind]:
            result["coverage"][kind] = {"paired_tasks": list(values[kind]),
                                        "excluded_tasks": sorted(set(kinds[kind]) - set(values[kind]))}
        if values[kind]:
            result[kind] = round(stats.mean(values[kind].values()), 4)
    shared = list(values["team"])
    if shared:
        result["team_against_joined"] = {rule: difference(values["team"], joined, shared) for rule, joined in joinings.items()}
        result["gain_from_exchange"] = {**result["team_against_joined"][baseline], "baseline": baseline}
    both = [t for t in shared if t in values["single"]]
    if both:
        result["team_against_single"] = difference(values["team"], values["single"], both)
    after = [(right[t][m], r["right"]) for t in shared for m, r in kinds["team"][t].items() if m in members]
    if after:
        result["after_exchange"] = {"answers": len(after), "tasks": len({t for t in shared if None not in kinds["team"][t]}),
                                    "wrong_then_right": round(stats.mean(b > a for a, b in after), 4),
                                    "right_then_wrong": round(stats.mean(b < a for a, b in after), 4)}
    if cost:
        def matched_cost(shared, arrangements):
            return {"tasks": shared, "mean_total": {
                kind: round(stats.mean(sum(r["cost"] for r in kinds[kind][t].values()) for t in shared), 4)
                for kind in arrangements}}

        result["cost"] = {"field": cost, "independent": matched_cost(tasks, ["independent"]),
                          "team_scope": "entire run, including initial answers, exchange and final decision"}
        if shared:
            result["cost"]["team_against_joined"] = matched_cost(shared, ["team", "independent"])
        if both:
            result["cost"]["team_against_single"] = matched_cost(both, ["team", "single"])
    return result
