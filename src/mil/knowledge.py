"""A local search index over guides, modules, method cards and papers."""

import json
import sqlite3
from contextlib import closing

from .catalog import DATA, read_json, text


def _records(catalog, modules):
    records = {}
    for name in modules:
        module = catalog.modules[name]
        records["module:" + name] = (text(module, "titles"), json.dumps(module, ensure_ascii=False), "module", name)
        for filename in (f for listed in module.get("knowledge", []) for f in catalog.translations(listed)):
            records["guide:" + filename] = (filename, catalog.asset("knowledge", filename).read_text(encoding="utf-8"),
                                            "guide", "mil://knowledge/" + filename)
    cards = {card for name in modules for card in catalog.modules[name].get("methods", [])}
    for method in read_json(DATA / "methods.json")["methods"]:
        if method["id"] in cards:
            records["method:" + method["id"]] = (method["name"], json.dumps(method, ensure_ascii=False), "method", method["id"])
    for paper in read_json(DATA / "papers.json")["papers"]:
        records["paper:" + paper["id"]] = (paper["title"], json.dumps(paper, ensure_ascii=False), "paper", paper.get("url") or paper["id"])
    return records


def build(manager, selections):
    """Index the selected modules' guides and method cards (every module when none is named), and the whole paper list."""
    modules = manager.catalog.select(selections or ["all"])
    path = manager.layout["databases"] / "research.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, title TEXT, body TEXT, kind TEXT, location TEXT)")
        for key, record in _records(manager.catalog, modules).items():
            con.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?)", (key, *record))
        count = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    return {"documents": count, "database": str(path), "modules": modules}


def search(manager, query, limit=20, kind=None):
    """Documents containing every word of the query, shortest match first."""
    path = manager.layout["databases"] / "research.sqlite"
    if not path.exists():
        return {"results": [], "next": "Build the index first: mil index"}
    terms = query.split()
    if not terms:
        raise ValueError("Give some words to search for")
    where = " AND ".join("(body LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\')" for _ in terms)
    values = []
    for term in terms:
        escaped = "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        values += [escaped, escaped]
    if kind:
        where += " AND kind = ?"
        values.append(kind)
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(f"SELECT * FROM documents WHERE {where} ORDER BY LENGTH(body) LIMIT ?",
                           (*values, max(1, min(int(limit), 100))))
        results = []
        for row in rows:
            position = row["body"].casefold().find(terms[0].casefold())
            results.append({"id": row["id"], "title": row["title"], "kind": row["kind"], "location": row["location"],
                            "excerpt": row["body"][max(0, position - 100): max(0, position) + 300]})
    return {"results": results}
