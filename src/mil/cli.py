"""Command line: every command prints JSON on stdout; progress goes to stderr."""

import argparse
import json
import sys

from .api import request


def _progress(value):
    print(json.dumps(value, ensure_ascii=False), file=sys.stderr, flush=True)


def build_parser():
    parser = argparse.ArgumentParser(prog="mil", description="Model Interpretability Lab")
    parser.add_argument("--space", help="persistent research space (default: $MIL_RESEARCH_SPACE or ~/.mil)")
    parser.add_argument("--lang", default="en", help="language of titles and summaries: en or zh-CN")
    parser.add_argument("--extension", help="a JSON file with additional catalogue entries")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help, *arguments):
        command = sub.add_parser(name, help=help)
        for flags, options in arguments:
            command.add_argument(*flags, **options)
        return command

    selections = (("selections",), {"nargs": "*", "help": "module ids, field:F, direction:F/D, bundle:B or all"})
    add("browse", "fields, directions and bundles", (("field",), {"nargs": "?"}))
    add("search", "find modules", (("query",), {"nargs": "?", "default": ""}), (("--field",), {}), (("--direction",), {}), (("--kind",), {}))
    add("methods", "method cards", (("query",), {"nargs": "?", "default": ""}), (("--family",), {}),
        (("--runnable",), {"action": "store_true", "help": "only methods with a bundled operation"}))
    add("rules", "what to do and what not to do, with reasons", (("area",), {"nargs": "?"}), (("--kind",), {"choices": ["do", "do-not"]}),
        (("--query",), {"default": ""}), (("--stage",), {"help": "question, design, measure, intervene, interpret, report, long-run, handover"}),
        (("--role",), {"help": "agent, researcher, scientist, engineer, newcomer, reader"}),
        (("--moment",), {"help": "a lab action such as run:probe or behavior:score:context"}),
        (("--audience",), {"help": "the reader a writing rule is about: follower, decider, scientist, newcomer, agent"}),
        (("--map",), {"action": "store_true", "help": "how the rules divide by area, stage, role, audience and moment"}))
    add("papers", "the paper list", (("query",), {"nargs": "?", "default": ""}), (("--topic",), {}), (("--limit",), {"type": int, "default": 30}),
        (("--arxiv",), {"action": "store_true", "help": "compare identifiers that were entered from memory with arXiv's records"}))
    add("resources", "a small trained model, models with dictionaries, benchmarks, datasets, services", (("--kind",), {}))
    add("describe", "operations of a study and their arguments", (("operation",), {"nargs": "?"}))
    add("context", "guides, skills, operations and method cards of a selection", selections)
    add("plan", "what preparing a selection would do", selections)
    add("prepare", "place a selection's files and make its software available", selections,
        (("--resources-only",), {"action": "store_true", "help": "files only, no software"}),
        (("--python",), {"help": "interpreter used to create environments"}),
        (("--index-url",), {"help": "package index for pip"}), (("--find-links",), {}), (("--offline",), {"action": "store_true"}))
    add("installed", "prepared modules and interpreters")
    add("bind", "use an existing interpreter or program for a component", (("component",), {}), (("program",), {"nargs": "+"}))
    add("remove", "remove modules; shared and edited files stay", selections)
    add("reference", "reference models with a known mechanism; with a name, train it and print what was measured",
        (("name",), {"nargs": "?"}), (("--seed",), {"type": int, "default": 0}),
        (("--steps",), {"action": "store_true", "help": "the mechanism through training, per saved step (modadd)"}),
        (("--sources",), {"action": "store_true", "help": "training-data attribution where the source example is known (modadd)"}),
        (("--dose",), {"action": "store_true", "help": "steering where the response to each dose is known (belief)"}))
    add("run", "run a study", (("study",), {}), (("--output",), {"required": True}))
    add("exec", "run a command with a prepared component's interpreter", (("component",), {}), (("arguments",), {"nargs": argparse.REMAINDER}))
    add("start", "the way in for one kind of user: agent, researcher, scientist, engineer, newcomer, reader", (("role",), {"nargs": "?"}))
    add("project", "create a project folder", (("path",), {}), (("--title",), {"required": True}), (("--question",), {}),
        (("--mode",), {"choices": ["alone", "together", "team"], "default": "together", "help": "the agent works alone, with a person, or with other agents through the state page"}), selections)
    add("resume", "what to read before acting in a project: state, brief, latest results, rules for a long project", (("path",), {}))
    add("design", "routes from a question to experiments", (("--question",), {"required": True}),
        (("--access",), {"choices": ["weights", "api", "agent"], "default": "weights"}))
    add("index", "build the local search index", selections)
    add("lookup", "search the local index", (("query",), {}), (("--kind",), {}), (("--limit",), {"type": int, "default": 20}))
    add("connect", "query a literature or interpretability service", (("provider",), {}), (("query",), {"nargs": "?", "default": ""}),
        (("--limit",), {"type": int, "default": 10}), (("--options",), {"help": "JSON object"}))
    behavior = add("behavior", "behavioural experiments under paired conditions",
                   (("step",), {"choices": ["items", "requests", "rows", "second", "run", "simulate", "score", "compare", "sweep", "cross", "frontier", "profile", "calibrate", "team"]}),
                   (("design",), {"nargs": "?"}))
    for flag in ("--items", "--requests", "--responses", "--records", "--output", "--model", "--endpoint", "--key-env",
                 "--prior", "--outcome", "--condition", "--unit", "--factor", "--rows", "--columns", "--cost", "--by",
                 "--ability", "--support", "--usual", "--alone", "--confidence", "--task", "--member", "--score", "--arrangement",
                 "--prediction", "--target"):
        behavior.add_argument(flag)
    behavior.add_argument("--binary", action="store_true", help="team: correctness-only records of a two-answer task")
    behavior.add_argument("--baseline", choices=["vote", "majority", "plurality", "summed_score", "best_on_other_tasks"],
                          help="team: independent joining used for the exchange contrast (default: vote)")
    behavior.add_argument("--repeats", type=int, default=1)
    behavior.add_argument("--workers", type=int, default=4)
    behavior.add_argument("--tendencies", help="JSON object for simulate")
    behavior.add_argument("--save", metavar="NAME", help="keep the result in the research space under this model's or agent's name")
    behavior.add_argument("--auto", action="store_true", help="context design: add the variants every scene can have")
    behavior.add_argument("--tools", choices=["text", "native"], help="context design: how tool results are written")
    add("self", "what has been measured about a model or agent and kept with --save", (("name",), {"nargs": "?"}))
    add("trajectory", "agent run records", (("what",), {"choices": ["summary", "branches", "rows", "delivery", "scene"]}), (("records",), {}),
        (("--baseline",), {"default": "continue"}), (("--output",), {}),
        (("--run",), {"help": "scene: the run of the step"}), (("--step",), {"type": int, "help": "scene: the step to turn into a scene"}))
    add("export", "write a plugin package for another host", (("--output",), {"required": True}), selections)
    add("request", "one JSON request from a file or - for stdin", (("file",), {}))
    add("serve", "MCP server on stdio")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        from .mcp import serve
        return serve()
    if args.command == "request":
        payload = json.loads(sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read())
    else:
        payload = {k: v for k, v in vars(args).items() if v is not None and v is not False and k not in ("command", "lang")}
        payload.update(action=args.command, language=args.lang)
        if args.command == "prepare":
            payload["software"] = not payload.pop("resources_only", False)
            payload["options"] = {k: payload.pop(k) for k in ("python", "index_url", "find_links", "offline") if k in payload}
        elif args.command == "bind":
            payload["command"] = payload.pop("program")
        elif args.command == "exec":
            payload["arguments"] = [a for a in payload.get("arguments", []) if a != "--"]
        elif args.command == "project":
            payload["brief"] = {"question": payload.pop("question")} if "question" in payload else {}
        elif args.command == "design":
            payload["brief"] = {"question": payload.pop("question"), "access": payload.pop("access")}
        elif args.command == "connect" and "options" in payload:
            payload["options"] = json.loads(payload["options"])
        elif args.command == "behavior":
            if "tendencies" in payload:
                payload["tendencies"] = json.loads(payload["tendencies"])
            if "key_env" not in payload:
                payload["key_env"] = "OPENAI_API_KEY"
    try:
        result = request(payload, _progress)
    except Exception as error:
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
