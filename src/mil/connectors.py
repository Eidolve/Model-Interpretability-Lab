"""Literature and interpretability services over HTTP, standard library only.

    arxiv            papers by words or by identifier
    openalex         papers with citation counts
    semanticscholar  papers with citation counts and their references
    huggingface      model checkpoints and dictionary repositories on the Hub
    neuronpedia      one feature's record, and steering by a feature

Keys are read from the environment when a service needs one
(``SEMANTIC_SCHOLAR_API_KEY``, ``HF_TOKEN``, ``NEURONPEDIA_API_KEY``).
The official ``neuronpedia`` and ``huggingface_hub`` packages cover more.
"""

import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ATOM = "{http://www.w3.org/2005/Atom}"


def _get(url, headers=None, timeout=30):
    request = urllib.request.Request(url, headers={"User-Agent": "model-interpretability-lab", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return reply.read().decode("utf-8")


def _post(url, body, headers=None, timeout=120):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "model-interpretability-lab",
                                              **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def arxiv(query="", limit=10, options=None):
    """``options={"ids": ["2211.00593", ...]}`` looks identifiers up; otherwise ``query`` is searched."""
    options = options or {}
    parameters = {"max_results": limit}
    if options.get("ids"):
        parameters["id_list"] = ",".join(options["ids"])
    else:
        parameters.update(search_query="all:" + query, sortBy=options.get("sort", "relevance"))
    root = ET.fromstring(_get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(parameters)))
    results = []
    for entry in root.iter(ATOM + "entry"):
        results.append({"id": entry.findtext(ATOM + "id", "").rsplit("/abs/", 1)[-1],
                        "title": " ".join(entry.findtext(ATOM + "title", "").split()),
                        "authors": [a.findtext(ATOM + "name", "") for a in entry.iter(ATOM + "author")],
                        "published": entry.findtext(ATOM + "published", "")[:10],
                        "summary": " ".join(entry.findtext(ATOM + "summary", "").split()),
                        "url": entry.findtext(ATOM + "id", "")})
    return results


def openalex(query, limit=10, options=None):
    parameters = {"search": query, "per-page": limit}
    if (options or {}).get("mailto"):
        parameters["mailto"] = options["mailto"]
    data = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(parameters)))
    return [{"id": w.get("id"), "title": w.get("title"), "year": w.get("publication_year"), "cited_by": w.get("cited_by_count"),
             "doi": w.get("doi"), "authors": [a["author"]["display_name"] for a in w.get("authorships", [])[:8]]}
            for w in data.get("results", [])]


def semanticscholar(query, limit=10, options=None):
    """``options={"paper": "arXiv:2211.00593", "references": true}`` reads one paper and what it cites."""
    options = options or {}
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    headers = {"x-api-key": key} if key else {}
    base = "https://api.semanticscholar.org/graph/v1/paper/"
    fields = "title,year,citationCount,externalIds,authors"
    if options.get("paper"):
        tail = "/references" if options.get("references") else ""
        url = base + urllib.parse.quote(options["paper"]) + tail + "?" + urllib.parse.urlencode({"fields": fields, "limit": limit})
        data = json.loads(_get(url, headers))
        return data.get("data", data)
    data = json.loads(_get(base + "search?" + urllib.parse.urlencode({"query": query, "limit": limit, "fields": fields}), headers))
    return data.get("data", [])


def huggingface(query, limit=10, options=None):
    """Checkpoints matching ``query``; ``options={"repo": "google/gemma-scope-2-4b-pt"}`` lists one repository's files."""
    options = options or {}
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": "Bearer " + token} if token else {}
    if options.get("repo"):
        data = json.loads(_get("https://huggingface.co/api/models/" + options["repo"], headers))
        return {"id": data.get("id"), "tags": data.get("tags"), "files": [s["rfilename"] for s in data.get("siblings", [])][:500]}
    parameters = {"search": query, "limit": limit, "sort": "downloads", "direction": -1}
    return [{"id": m.get("id"), "downloads": m.get("downloads"), "tags": m.get("tags", [])[:12]}
            for m in json.loads(_get("https://huggingface.co/api/models?" + urllib.parse.urlencode(parameters), headers))]


def neuronpedia(query="", limit=10, options=None):
    """``options={"model": ..., "source": ..., "index": ...}`` reads one feature's record.

    With ``"steer": {...}`` the body is posted to the steering endpoint as its
    documentation describes (``prompt``, ``modelId``, ``features``, ``n_tokens``,
    ``temperature``, ``strength_multiplier``, ``seed``, ``steer_method``).
    """
    options = options or {}
    key = os.environ.get("NEURONPEDIA_API_KEY")
    headers = {"x-api-key": key} if key else {}
    base = "https://www.neuronpedia.org/api/"
    if options.get("steer"):
        return _post(base + "steer", options["steer"], headers)
    if not all(k in options for k in ("model", "source", "index")):
        raise ValueError("Give model, source and index, for example gemma-2-2b, 20-gemmascope-res-16k, 3124")
    return json.loads(_get(f"{base}feature/{options['model']}/{options['source']}/{options['index']}", headers))


PROVIDERS = {"arxiv": arxiv, "openalex": openalex, "semanticscholar": semanticscholar, "huggingface": huggingface,
             "neuronpedia": neuronpedia}


def search(provider, query="", limit=10, options=None):
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Available: {', '.join(PROVIDERS)}")
    return PROVIDERS[provider](query, limit, options)
