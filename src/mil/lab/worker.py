"""Run one request in the interpreter that has torch: JSON on stdin, JSON on stdout, progress on stderr."""

import json
import sys


def main():
    request = json.loads(sys.stdin.read())

    def progress(value):
        print(json.dumps(value, ensure_ascii=False), file=sys.stderr, flush=True)

    if request["action"] == "study":
        from .study import run_study

        result = run_study(request["study"], request["output"], request.get("base", "."), request.get("root"), progress)
    elif request["action"] == "reference":
        from . import reference
        from .study import facts

        if request.get("dose"):
            result = reference.dose_response(request["name"], request.get("root"), request.get("seed", 0), progress)
        elif request.get("sources"):
            result = reference.sources(request["name"], request.get("seed", 0), progress)
        elif request.get("steps"):
            result = reference.through_training(request["name"], request.get("root"), request.get("seed", 0), progress)
        else:
            result = facts(request["name"], request.get("root"), request.get("seed", 0), progress)
    else:
        raise ValueError("Unknown action: " + request["action"])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
