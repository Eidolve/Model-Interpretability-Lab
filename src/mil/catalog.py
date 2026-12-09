"""One catalogue supplies navigation, preparation and research context.

Fields hold directions, directions list modules, modules name software
components, method cards, guides and a skill. A module may sit under several
directions; its files are prepared once.
"""

import copy
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
KINDS = ("fields", "modules", "components", "bundles", "resources")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def text(item, key, language="en"):
    """``titles`` / ``summaries`` in the asked language, falling back to English."""
    values = item.get(key) or {}
    return values.get(language) or values.get(language.split("-")[0]) or values.get("en") or ""


class Catalog:
    def __init__(self, extension=None):
        self.extension_root = Path(extension).resolve().parent if extension else None
        self.data = read_json(DATA / "catalog.json")
        if extension:
            extra = read_json(extension)
            for kind in KINDS:
                existing = {x["id"] for x in self.data[kind]}
                for item in extra.get(kind, []):
                    if item["id"] in existing:
                        raise ValueError(f"Duplicate {kind} entry: {item['id']}")
                    self.data[kind].append(item)
                    existing.add(item["id"])
        for kind in KINDS:
            setattr(self, kind, {x["id"]: x for x in self.data[kind]})
        self._check()

    def _check(self):
        for field in self.fields.values():
            seen = set()
            for direction in field["directions"]:
                if direction["id"] in seen:
                    raise ValueError(f"Duplicate direction in {field['id']}: {direction['id']}")
                seen.add(direction["id"])
                for name in direction["modules"]:
                    if name not in self.modules:
                        raise ValueError(f"Unknown module {name} in {field['id']}/{direction['id']}")
        for module in self.modules.values():
            for name in module.get("requires", []):
                if name not in self.modules:
                    raise ValueError(f"Unknown module dependency: {name}")
            for name in module.get("components", []):
                if name not in self.components:
                    raise ValueError(f"Unknown software component: {name}")
            for kind, names in (("knowledge", module.get("knowledge", [])), ("workflows", module.get("workflows", [])),
                                ("prompts", module.get("prompts", []))):
                for name in names:
                    if not self.asset(kind, name).is_file():
                        raise ValueError(f"Module {module['id']} names a missing {kind} file: {name}")
            if module.get("skill") and not self.asset("skills", module["skill"] + "/SKILL.md").is_file():
                raise ValueError(f"Module {module['id']} names a missing skill: {module['skill']}")
        for bundle in self.bundles.values():
            self.select(bundle["modules"])

    # -- navigation ---------------------------------------------------------
    def browse(self, field=None, language="en"):
        fields = [self.fields[field]] if field else self.fields.values()
        rows = []
        for item in fields:
            rows.append({"id": item["id"], "title": text(item, "titles", language), "summary": text(item, "summaries", language),
                         "directions": [{"id": d["id"], "title": text(d, "titles", language), "modules": d["modules"]}
                                        for d in item["directions"]],
                         "module_count": len({m for d in item["directions"] for m in d["modules"]})})
        return {"fields": rows, "module_count": len(self.modules),
                "bundles": [{"id": b["id"], "title": text(b, "titles", language), "modules": b["modules"]}
                            for b in self.bundles.values()]}

    def select(self, selections):
        """Expand field, direction and bundle selections and module dependencies into module ids."""
        chosen, visiting = [], set()

        def add(name):
            if name in chosen:
                return
            if name in visiting:
                raise ValueError(f"Circular module dependency: {name}")
            if name not in self.modules:
                raise ValueError(f"Unknown module: {name}")
            visiting.add(name)
            for dependency in self.modules[name].get("requires", []):
                add(dependency)
            visiting.remove(name)
            chosen.append(name)

        for selection in selections:
            if selection == "all":
                names = list(self.modules)
            elif selection.startswith("field:"):
                if selection[6:] not in self.fields:
                    raise ValueError(f"Unknown field: {selection[6:]}")
                names = [m for d in self.fields[selection[6:]]["directions"] for m in d["modules"]]
            elif selection.startswith("direction:"):
                field_id, _, direction_id = selection[10:].partition("/")
                direction = next((d for d in self.fields.get(field_id, {"directions": []})["directions"]
                                  if d["id"] == direction_id), None)
                if direction is None:
                    raise ValueError(f"Unknown direction: {selection}")
                names = direction["modules"]
            elif selection.startswith("bundle:"):
                if selection[7:] not in self.bundles:
                    raise ValueError(f"Unknown bundle: {selection[7:]}")
                names = self.bundles[selection[7:]]["modules"]
            else:
                names = [selection]
            for name in names:
                add(name)
        return chosen

    def paths(self, module):
        return [{"field": f["id"], "direction": d["id"]} for f in self.fields.values() for d in f["directions"]
                if module in d["modules"]]

    def search(self, query="", field=None, direction=None, kind=None, language="en"):
        if direction and not field:
            raise ValueError("A direction needs its field")
        allowed = set(self.select([f"direction:{field}/{direction}" if direction else f"field:{field}"])) if field else set(self.modules)
        terms = query.casefold().split()
        results = []
        for item in self.modules.values():
            if item["id"] not in allowed or (kind and item["kind"] != kind):
                continue
            haystack = json.dumps(item, ensure_ascii=False).casefold()
            if all(term in haystack for term in terms):
                results.append({"id": item["id"], "title": text(item, "titles", language),
                                "summary": text(item, "summaries", language), "kind": item["kind"],
                                "operations": item.get("operations", []), "components": item.get("components", []),
                                "paths": self.paths(item["id"])})
        return results

    # -- reference data -----------------------------------------------------
    def methods(self, query="", family=None, operation=None):
        terms = query.casefold().split()
        return [m for m in read_json(DATA / "methods.json")["methods"]
                if (not family or m["family"] == family) and (operation is None or bool(m.get("operation")) == operation)
                and all(t in json.dumps(m, ensure_ascii=False).casefold() for t in terms)]

    def papers(self, query="", topic=None, limit=30):
        terms = query.casefold().split()
        found = [p for p in read_json(DATA / "papers.json")["papers"]
                 if (not topic or topic in p.get("topics", []))
                 and all(t in json.dumps(p, ensure_ascii=False).casefold() for t in terms)]
        return found[:limit]

    def operations(self, name=None):
        """The study format and the list of operations; with a name, one operation in full."""
        described = read_json(DATA / "operations.json")
        entries = described["operations"]
        if name is None:
            return {"study": described["study"],
                    "operations": [{"id": e["id"], "summary": e["summary"], "needs": e["needs"]} for e in entries]}
        entry = next((e for e in entries if e["id"] == name), None)
        if entry is None:
            raise ValueError(f"Unknown operation: {name}. Available: {', '.join(e['id'] for e in entries)}")
        return entry

    def context(self, selections, language="en"):
        """Everything an agent reads before working with the selected modules."""
        modules = [copy.deepcopy(self.modules[m]) for m in self.select(selections)]
        guides, skills = {}, {}
        for module in modules:
            for name in module.get("knowledge", []):
                chosen = self.guide(name, language)
                guides[chosen] = self.asset("knowledge", chosen).read_text(encoding="utf-8")
            if module.get("skill"):
                skills[module["skill"]] = self.asset("skills", module["skill"] + "/SKILL.md").read_text(encoding="utf-8")
        wanted = {op for module in modules for op in module.get("operations", [])}
        cards = {card for module in modules for card in module.get("methods", [])}
        areas = sorted({area for module in modules for area in self.areas(module["id"])})
        return {"modules": modules, "knowledge": guides, "skills": skills,
                "operations": [e for e in read_json(DATA / "operations.json")["operations"] if e["id"] in wanted],
                "methods": [m for m in read_json(DATA / "methods.json")["methods"] if m["id"] in cards],
                "rules": [rule for area in areas for rule in self.rules(area, language=language)]}

    def guide(self, name, language="en"):
        """The file of a guide in the asked language: ``NAME.zh-CN.md`` beside ``NAME.md`` when it exists, else ``NAME.md``."""
        translated = f"{name[:-3]}.{language}.md"
        return translated if language != "en" and self.asset("knowledge", translated).is_file() else name

    def translations(self, name):
        """Every language version of a guide that is present, the original first."""
        folder = self.asset("knowledge", name).parent
        return [name] + sorted(p.name for p in folder.glob(name[:-3] + ".*.md"))

    def areas(self, module):
        """The rule areas that apply to a module: ``all``, and those of the fields and directions it sits in."""
        known = read_json(DATA / "standards.json")["areas"]
        found = {"all"}
        for field in self.fields.values():
            for direction in field["directions"]:
                if module in direction["modules"]:
                    found |= {name for name in (field["id"], direction["id"]) if name in known}
        if module in ("research-writing", "study-records"):
            found.add("writing")
        if module in ("purpose", "study-records", "self-knowledge", "long-projects"):
            found.add("process")
        if module in ("purpose", "starting-points", "guidance-delivery"):
            found.add("environment")
        return found

    def rules(self, area=None, kind=None, query="", language="en", stage=None, role=None, moment=None, audience=None):
        """What to do and what not to do, each with its reason.

        Filters: ``area`` (topic), ``stage`` (where in a study), ``role`` (who
        it is for; rules without roles are for whoever runs the study),
        ``moment`` (the lab action at which it applies), ``audience`` (the
        reader a writing rule is about), ``kind`` (``do`` / ``do-not``),
        ``query`` (words).
        """
        data = read_json(DATA / "standards.json")
        for name, value, known in (("area", area, data["areas"]), ("stage", stage, data["stages"]), ("role", role, data["roles"])):
            if value and value not in known:
                raise ValueError(f"{name}: " + ", ".join(known))
        words = query.casefold().split()
        out = []
        for rule in data["rules"]:
            if (area and rule["area"] != area) or (kind and rule["kind"] != kind) or (stage and rule["stage"] != stage):
                continue
            if role and rule.get("roles") and role not in rule["roles"]:
                continue
            if moment and moment not in rule.get("moments", []):
                continue
            if audience and rule.get("for") != audience:
                continue
            body = " ".join(rule["text"].values()).casefold()
            if all(word in body for word in words):
                out.append({"id": rule["id"], "area": rule["area"], "stage": rule["stage"], "kind": rule["kind"],
                            "rule": text(rule, "text", language), "why": text(rule, "why", language),
                            **({"roles": rule["roles"]} if rule.get("roles") else {}),
                            **({"for": rule["for"]} if rule.get("for") else {})})
        return out

    def rules_map(self, language="en"):
        """The shape of the guidance: how many rules per area, stage, role and audience, and the moments at which rules appear."""
        data = read_json(DATA / "standards.json")
        rules = data["rules"]

        def count(key, names, pick):
            return [{"id": name, "title": text({"t": title}, "t", language), "rules": sum(1 for r in rules if pick(r, name))}
                    for name, title in names.items()]

        return {"rules": len(rules),
                "areas": count("area", data["areas"], lambda r, n: r["area"] == n),
                "stages": count("stage", data["stages"], lambda r, n: r["stage"] == n),
                "roles": count("roles", data["roles"], lambda r, n: n in r.get("roles", [])),
                "audiences": sorted({r["for"] for r in rules if r.get("for")}),
                "moments": sorted({m for r in rules for m in r.get("moments", [])})}

    def guidance(self, moments, language="en", limit=4, role=None):
        """The few rules that apply to what was just done: the most particular moment first, then the rules written for the fewest moments.

        ``moments`` are names such as ``run``, ``run:probe``,
        ``behavior:score:context``. A rule listing a moment under ``unless``
        is left out when that moment is present too: the step it asks for was
        taken.
        """
        present = set(moments)
        chosen = []
        for rule in read_json(DATA / "standards.json")["rules"]:
            hits = present & set(rule.get("moments", []))
            if not hits or present & set(rule.get("unless", [])):
                continue
            if role and rule.get("roles") and role not in rule["roles"]:
                continue
            chosen.append((-max(hit.count(":") for hit in hits), len(rule["moments"]), len(chosen), rule))
        return [{"id": rule["id"], "kind": rule["kind"], "rule": text(rule, "text", language), "why": text(rule, "why", language)}
                for *_, rule in sorted(chosen, key=lambda item: item[:3])[:limit]]

    def asset(self, kind, name):
        if self.extension_root and (self.extension_root / kind / name).is_file():
            return self.extension_root / kind / name
        return DATA / kind / name
