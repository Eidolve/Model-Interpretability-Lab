"""A research project: the question, the state of what is known, the studies and what was found.

``design`` goes from a question to the kinds of study that answer it.
``create`` makes the folder. ``resume`` is what to read when starting or
continuing work in it. ``start`` gives the way in for each kind of user.
"""

import json
from datetime import datetime
from pathlib import Path

from .catalog import DATA, read_json, text

BRIEF = """# {title}

## Question
{question}

## What would count as an answer
{answer}

## Model and behaviour
{model}

## Competing explanations
{explanations}

## Experiments
List each experiment with the explanation it would rule out and the result that would do so.

## Findings
Write each finding with the numbers and the reference measurement beside them.
"""

STATE = {
    "en": """# State of the project

Rewrite this page when a round ends. It is what a later session, another agent or a person continues from.

## Goal
{goal}

## How the work is done
{mode}

## Known
Each item with the result that established it (study, task, number, reference).

## Explanations still open
Each with the experiment that would separate it from the others.

## Ruled out
Each with the result that ruled it out.

## Predictions
Written before the experiment; the outcome added afterwards.

## Not run
What a reader might assume was done and was not.

## Next
One question and the one experiment for it.
""",
    "zh-CN": """# 项目状态

每一轮结束时重写这一页。之后的会话、另一个 agent 或人，都从这一页继续。

## 目标
{goal}

## 工作方式
{mode}

## 已知
每一条附上确立它的结果（研究任务、任务编号、数字、参考量）。

## 仍未排除的解释
每一条附上能把它和其他解释分开的实验。

## 已排除
每一条附上排除它的结果。

## 预测
在实验之前写下；结果出来后补上兑现情况。

## 没有运行的
读者可能以为做过、其实没有做的内容。

## 下一步
一个问题，和回答它的一个实验。
""",
}
MODES = {
    "alone": {"en": "The agent works alone. It decides small things itself and stops only at a decision that cannot be undone and could go either way.",
              "zh-CN": "agent 独自工作。小事自己决定，只在无法撤回且两种选择都说得通的决定前停下。"},
    "together": {"en": "A person and the agent work together. The person sets the goal and judges at decision points; the agent brings options, their costs and its own choice.",
                 "zh-CN": "人与 agent 一起工作。人定目标并在决策点上判断；agent 给出选项、各自的代价和自己的选择。"},
    "team": {"en": "Several agents work on the project through this page. Each open explanation has one holder, named beside it. "
                   "When independent judgements are needed, collect each prediction separately before the experiment; "
                   "publish them here after every member has answered. "
                   "A result is known to the team once it stands under Known with what it rests on.",
             "zh-CN": "几个 agent 通过这一页共同做这个项目。每条仍未排除的解释有一个持有者，名字写在旁边。"
                      "需要独立判断时，在实验之前分别收集各成员的预测，等所有成员回答后再放到这一页。"
                      "一个结果连同它的依据写进“已知”之后，才算团队知道了它。"},
}


def _mode(root, content="", default="together"):
    config = root / "project.json"
    if config.exists():
        mode = json.loads(config.read_text(encoding="utf-8"))["mode"]
        if mode not in MODES:
            raise ValueError("project.json mode is alone, together or team")
        return mode
    # Projects made before project.json kept the mode only in the state page.
    for name, texts in MODES.items():
        if any(value.split(". ", 1)[0].split("。", 1)[0] in content for value in texts.values()):
            return name
    return default


def create(path, title, brief=None, selections=(), catalog=None, language="en", mode="together"):
    """Create ``brief.md``, ``state.md``, an empty first study and the folders a project uses. Existing files are kept."""
    root = Path(path)
    brief = brief or {}
    lang = language if language in STATE else "en"
    if mode not in MODES:
        raise ValueError("mode is alone, together or team")
    state = root / "state.md"
    mode = _mode(root, state.read_text(encoding="utf-8") if state.exists() else "", mode)
    for folder in ("studies", "results", "data", "notes", "writing"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    explanations = brief.get("explanations") or ["(first explanation)", "(second explanation)"]
    question = brief.get("question", "(the behaviour to explain)")
    files = {
        "project.json": json.dumps({"mode": mode}, indent=2) + "\n",
        "brief.md": BRIEF.format(title=title, question=question, answer=brief.get("answer", "(which measurement would settle it)"),
                                 model=brief.get("model", "(checkpoint, prompts, the score that measures the behaviour)"),
                                 explanations="\n".join(f"{i + 1}. {e}" for i, e in enumerate(explanations))),
        "state.md": STATE[lang].format(goal=question, mode=MODES[mode][lang]),
        "studies/first.json": json.dumps({"title": title, "question": brief.get("question", ""), "model": brief.get("model_spec", "reference:induction"),
                                          "data": {}, "tasks": []}, ensure_ascii=False, indent=2) + "\n",
    }
    written = []
    for name, content in files.items():
        if not (root / name).exists():
            (root / name).write_text(content, encoding="utf-8")
            written.append(str(root / name))
    modules = catalog.select(selections) if catalog and selections else []
    if modules:
        (root / "modules.json").write_text(json.dumps({"modules": modules}, indent=2) + "\n", encoding="utf-8")
    return {"project": str(root), "mode": mode, "written": written, "modules": modules,
            "next": "Fill brief.md and state.md, then add tasks to studies/first.json; `mil describe` lists the operations. "
                    "Start every later session with `mil resume` on this folder."}


def resume(path, catalog, language="en"):
    """What to read before acting in a project: its state page, its brief, its studies and latest results, and the rules for a long project."""
    root = Path(path)
    if not (root / "brief.md").exists():
        raise ValueError(f"{root} is not a project folder; create one with `mil project`")
    state = root / "state.md"
    results = sorted(root.glob("results/*/results.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    content = state.read_text(encoding="utf-8") if state.exists() else ""
    mode = _mode(root, content)
    left_out = {"alone": ("process-06", "process-07", "process-11", "process-12"), "together": ("process-05", "process-11", "process-12"),
                "team": ("process-06", "process-07")}[mode]
    rules = [r for r in catalog.rules("process", language=language) if r["id"] not in left_out]
    return {"project": str(root), "mode": mode, "state": content or None, "brief": (root / "brief.md").read_text(encoding="utf-8"),
            "studies": sorted(str(p.relative_to(root)) for p in root.glob("studies/*.json")),
            "results": [{"report": str(p.relative_to(root)), "written": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes")}
                        for p in results[:8]],
            "rules": rules,
            **({} if content else {"missing": "state.md; write it from brief.md and the results before going on"})}


def design(catalog, brief, language="en"):
    """Kinds of study that answer the question: for each, the modules, the first step, what counts as an answer and what it does not show."""
    data = read_json(DATA / "questions.json")
    question = (brief.get("question") or "").casefold()
    access = brief.get("access", "weights")  # weights | api | agent
    routes = []
    for entry in data["questions"]:
        if access not in entry["access"] and not any(word in question for word in entry.get("keywords", ())):
            continue
        routes.append({"id": entry["id"], "route": text(entry, "route", language), "use_when": text(entry, "when", language),
                       "answer": text(entry, "answer", language), "does_not_show": text(entry, "not_shown", language),
                       "modules": [{"id": m, "title": text(catalog.modules[m], "titles", language)}
                                   for m in entry["modules"] if m in catalog.modules],
                       "first_step": text(entry, "first", language)})
    return {"question": brief.get("question", ""), "access": access, "routes": routes, "before_any_route": text(data, "before", language)}


def start(catalog, role=None, language="en"):
    """The way into the lab for one kind of user; without a role, the kinds and what each needs."""
    data = read_json(DATA / "perspectives.json")
    names = read_json(DATA / "standards.json")["roles"]
    if not role:
        return {"roles": [{"id": r["id"], "who": names[r["id"]].get(language, names[r["id"]]["en"]), "needs": text(r, "needs", language)}
                          for r in data["roles"]],
                "always": text(data, "always", language), "next": "mil start ROLE"}
    entry = next((r for r in data["roles"] if r["id"] == role), None)
    if entry is None:
        raise ValueError("role: " + ", ".join(r["id"] for r in data["roles"]))
    own = [r for r in catalog.rules(language=language) if role in r.get("roles", [])]
    return {"role": role, "who": names[role].get(language, names[role]["en"]), "needs": text(entry, "needs", language),
            "path": [{"do": step["do"], "why": text(step, "why", language)} for step in entry["path"]],
            "modules": [{"id": m, "title": text(catalog.modules[m], "titles", language)} for m in entry["modules"]],
            "rules": [{k: r[k] for k in ("id", "kind", "rule", "why")} for r in own],
            "always": text(data, "always", language)}
