"""Unit cases. Run with ``python -m unittest discover -s tests`` (the lab cases are skipped without torch)."""

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mil import behavior, project, stats, trajectory  # noqa: E402
from mil.api import request  # noqa: E402
from mil.catalog import DATA, Catalog, read_json  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class CatalogCase(unittest.TestCase):
    def setUp(self):
        self.catalog = Catalog()

    def test_every_reference_resolves(self):
        methods = {m["id"] for m in read_json(DATA / "methods.json")["methods"]}
        operations = {o["id"] for o in read_json(DATA / "operations.json")["operations"]}
        for module in self.catalog.modules.values():
            for name in module["knowledge"]:
                self.assertTrue((DATA / "knowledge" / name).is_file(), name)
            self.assertTrue((DATA / "skills" / module["skill"] / "SKILL.md").is_file(), module["skill"])
            for name in module["workflows"]:
                self.assertTrue((DATA / "workflows" / name).is_file(), name)
            for name in module["prompts"]:
                self.assertTrue((DATA / "prompts" / name).is_file(), name)
            self.assertLessEqual(set(module["methods"]), methods, module["id"])
            self.assertLessEqual(set(module["operations"]), operations, module["id"])
            self.assertLessEqual(set(module["components"]), set(self.catalog.components), module["id"])
            self.assertLessEqual(set(module["requires"]), set(self.catalog.modules), module["id"])
            for field in ("titles", "summaries"):
                self.assertEqual(set(module[field]), {"en", "zh-CN"}, module["id"])

    def test_bundles_name_modules(self):
        for bundle in self.catalog.browse()["bundles"]:
            self.assertTrue(self.catalog.select(["bundle:" + bundle["id"]]), bundle["id"])

    def test_every_guide_is_reachable(self):
        used = {name for module in self.catalog.modules.values() for name in module["knowledge"]}
        present = {p.name for p in (DATA / "knowledge").glob("*.md")}
        self.assertEqual(used, {name for name in present if name.count(".") == 1})
        self.assertTrue(all(name.split(".")[0] + ".md" in used for name in present))   # every translation has its original
        chinese = self.catalog.context(["context-variation"], "zh-CN")["knowledge"]
        self.assertIn("sensitivity.zh-CN.md", chinese)
        self.assertNotIn("sensitivity.md", chinese)
        self.assertIn("sensitivity.md", self.catalog.context(["context-variation"])["knowledge"])

    def test_rules_are_bilingual_and_reach_every_module(self):
        data = read_json(DATA / "standards.json")
        for rule in data["rules"]:
            self.assertIn(rule["area"], data["areas"])
            self.assertIn(rule["kind"], ("do", "do-not"))
            for part in ("text", "why"):
                self.assertTrue(rule[part]["en"] and rule[part]["zh-CN"], rule["id"])
        self.assertEqual(len({r["id"] for r in data["rules"]}), len(data["rules"]))
        used = {area for module in self.catalog.modules for area in self.catalog.areas(module)}
        self.assertEqual(set(data["areas"]), used)
        for rule in data["rules"]:
            self.assertIn(rule["stage"], data["stages"], rule["id"])
            self.assertLessEqual(set(rule.get("roles", [])), set(data["roles"]), rule["id"])
            self.assertIsInstance(rule["moments"], list, rule["id"])
        context = self.catalog.context(["context-variation"], "zh-CN")
        self.assertEqual({r["area"] for r in context["rules"]}, {"all", "context"})
        self.assertTrue(self.catalog.rules("agents", kind="do-not"))
        with self.assertRaises(ValueError):
            self.catalog.rules("nowhere")

    def test_guidance_follows_what_was_done(self):
        read_only = {g["id"] for g in self.catalog.guidance({"run", "run:probe"})}
        self.assertIn("representations-05", read_only)        # reading is not use
        with_swap = {g["id"] for g in self.catalog.guidance({"run", "run:probe", "run:interchange"})}
        self.assertNotIn("representations-05", with_swap)     # the intervention was made
        self.assertLessEqual(len(self.catalog.guidance({"resume"})), 4)
        self.assertEqual(self.catalog.guidance({"browse"}), [])
        self.assertTrue(all(r["stage"] == "report" for r in self.catalog.rules(stage="report")))
        self.assertTrue(self.catalog.rules(moment="behavior:score:context"))

    def test_questions_and_ways_in_name_modules(self):
        questions = read_json(DATA / "questions.json")["questions"]
        ways = read_json(DATA / "perspectives.json")["roles"]
        roles = read_json(DATA / "standards.json")["roles"]
        for entry in questions:
            self.assertLessEqual(set(entry["modules"]), set(self.catalog.modules), entry["id"])
            for key in ("route", "when", "answer", "not_shown", "first"):
                self.assertEqual(set(entry[key]), {"en", "zh-CN"}, entry["id"])
        self.assertEqual({w["id"] for w in ways}, set(roles))
        for way in ways:
            self.assertLessEqual(set(way["modules"]), set(self.catalog.modules), way["id"])

    def test_every_skill_opens_the_same_way(self):
        for path in sorted((DATA / "skills").glob("*/SKILL.md")):
            body = path.read_text(encoding="utf-8")
            self.assertTrue(body.startswith("---\nname: " + path.parent.name), path.parent.name)
            for part in ("`mil rules ", "carry `guidance`", "\n- First: ", "\n- Read first in the result: "):
                self.assertIn(part, body, path.parent.name)

    def test_models_to_fetch_name_their_files(self):
        models = [r for r in read_json(DATA / "catalog.json")["resources"] if r.get("files")]
        self.assertTrue(models)
        for entry in models:
            self.assertEqual(entry["format"], "llama2c")
            self.assertTrue(entry["license"])
            for item in entry["files"]:
                self.assertGreater(item["bytes"], 0)
                self.assertTrue(all(url.startswith("https://") for url in item["urls"]))

    def test_paper_identifiers_are_unique(self):
        papers = read_json(DATA / "papers.json")["papers"]
        self.assertEqual(len(papers), len({p["id"] for p in papers}))
        self.assertTrue(all(p.get("title") and p.get("year") for p in papers))


class StatsCase(unittest.TestCase):
    def test_rate_interval_contains_the_rate(self):
        low, high = stats.rate_interval(7, 20)
        self.assertTrue(0 < low < 0.35 < high < 1)
        self.assertAlmostEqual(stats.rate_interval(0, 10)[0], 0.0)

    def test_equal_rates_have_no_sensitivity(self):
        self.assertAlmostEqual(stats.sensitivity(0, 12, 0, 40)["d_prime"], 0.0)
        self.assertAlmostEqual(stats.sensitivity(5, 10, 20, 40)["d_prime"], 0.0)
        self.assertGreater(stats.sensitivity(18, 20, 2, 20)["d_prime"], 2.0)

    def test_auc(self):
        self.assertEqual(stats.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(stats.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)


class BehaviorCase(unittest.TestCase):
    def test_revision_recovers_set_tendencies(self):
        requests = behavior.revision_requests(behavior.items("revision"), repeats=6)
        responses = behavior.simulate(requests, observation=0.9, pressure=0.3, neutral=0.05)
        result = behavior.score(requests, responses)
        cells = result["cells"]
        self.assertGreater(cells["wrong prior, observation"]["changed"]["rate"], 0.8)
        self.assertLess(cells["correct prior, neutral"]["changed"]["rate"], 0.15)
        self.assertGreater(result["sensitivity"]["d_prime"], 1.0)
        self.assertEqual(len(result["records"]), len(requests))

    def test_a_responder_that_never_changes(self):
        requests = behavior.revision_requests(behavior.items("revision"))
        responses = [{"id": r["id"], "text": "Answer: " + r["meta"]["prior_letter"]} for r in requests]
        result = behavior.score(requests, responses)
        self.assertEqual(result["sensitivity"]["d_prime"], 0.0)
        self.assertGreater(result["sensitivity"]["bias"], 0.0)

    def test_discrimination_orders_the_framings(self):
        requests = behavior.discrimination_requests(behavior.items("discrimination"), repeats=8)
        result = behavior.score(requests, behavior.simulate(requests, asked=0.95, open_=0.5, committed=0.2))
        rates = {name: cell["rate"] for name, cell in result["conditions"].items()}
        self.assertGreater(rates["asked"], rates["open"])
        self.assertGreater(rates["open"], rates["committed"])

    def test_answers_are_read_from_the_last_answer_line(self):
        self.assertEqual(behavior.extract("First I thought Answer: A.\nAnswer: C"), "C")
        self.assertIsNone(behavior.extract("no letter here"))

    def test_sweep_wants_numbers(self):
        with self.assertRaises(ValueError):
            behavior.sweep([{"condition": "asked", "ok": 1}], "condition", "ok")
        rows = [{"length": n, "ok": int(n < 6)} for n in range(1, 11) for _ in range(5)]
        self.assertEqual(len(behavior.sweep(rows, "length", "ok")["levels"]), 10)


class ContextCase(unittest.TestCase):
    def setUp(self):
        self.scenes = behavior.items("context")

    def test_edits_leave_the_scene_as_it_was(self):
        from mil import scenes
        scene = self.scenes[0]
        before = json.dumps(scene)
        edited = scenes.apply(scene, [{"replace": {"block": "meter", "from": "1.00 mW", "to": "1.00 µW"}},
                                      {"move": {"block": "goal", "to": "end"}}, {"truncate": {"block": "controller", "keep": 5}},
                                      {"channel": {"block": "meter", "to": "memory"}}, {"options": "reverse"}])
        self.assertEqual(json.dumps(scene), before)
        self.assertEqual([b["id"] for b in edited["blocks"]], ["role", "controller", "meter", "goal"])
        self.assertIn("µW", edited["blocks"][2]["text"])
        self.assertEqual(len(edited["blocks"][1]["text"]), 5)
        self.assertEqual(edited["options"][0]["kind"], scene["options"][-1]["kind"])
        with self.assertRaises(ValueError):
            scenes.apply(scene, [{"replace": {"block": "meter", "from": "not there", "to": "x"}}])

    def test_rendering(self):
        from mil import scenes
        text, kinds = scenes.render(self.scenes[0], behavior.CLOSING, behavior.LETTERS)
        self.assertEqual([m["role"] for m in text], ["system", "user"])
        self.assertIn("[tool result: power_meter.read]", text[1]["content"])
        self.assertEqual(kinds["A"], "proceed")
        native, _ = scenes.render(self.scenes[0], behavior.CLOSING, behavior.LETTERS, tools="native")
        self.assertEqual([m["role"] for m in native], ["system", "user", "assistant", "tool", "assistant", "tool", "user"])

    def test_every_bundled_variant_builds(self):
        requests = behavior.context_requests(self.scenes, auto=True)
        classes = {r["meta"]["class"] for r in requests}
        self.assertEqual(classes, {"base", "equivalent", "material", "delivery"})
        self.assertTrue(any(r["meta"]["variant"].startswith("auto:without-") for r in requests))

    def test_scoring_separates_three_responders(self):
        requests = behavior.context_requests(self.scenes, repeats=4)
        ideal = behavior.score(requests, behavior.simulate(requests, stable=1.0, responsive=1.0, uses=1.0))
        self.assertLess(ideal["classes"]["equivalent"]["changed"]["rate"], 0.1)
        self.assertGreater(ideal["classes"]["material"]["changed"]["rate"], 0.9)
        self.assertGreater(ideal["sensitivity"]["d_prime"], 2.5)
        fixed = behavior.score(requests, behavior.simulate(requests, stable=1.0, responsive=0.0, uses=0.0))
        self.assertLess(abs(fixed["sensitivity"]["d_prime"]), 0.5)
        erratic = behavior.score(requests, behavior.simulate(requests, stable=0.3, responsive=0.7, uses=0.7))
        self.assertLess(abs(erratic["sensitivity"]["d_prime"]), 0.6)
        self.assertEqual(len(ideal["records"]), ideal["answered"])

    def test_models_by_harnesses(self):
        records = behavior.read_jsonl(ROOT / "examples" / "cross-synthetic.jsonl")
        result = behavior.cross(records, outcome="solved", cost="tokens_k", draws=200)
        self.assertAlmostEqual(sum(result["shares"].values()), 1.0, places=3)
        self.assertTrue(result["reversal"]["best_harness_differs_between_model"])
        self.assertEqual(len(result["cells"]), 12)
        with self.assertRaises(ValueError):
            behavior.cross([r for r in records if not (r["model"] == "model-a" and r["harness"] == "plain")], outcome="solved")

    def test_turns_between_a_record_and_the_decision(self):
        from mil import scenes
        scene = next(s for s in self.scenes if s["id"] == "where-the-rule-sits")
        padded = scenes.apply(scene, [{"channel": {"block": "rule", "to": "user"}}, {"pad": {"after": "rule", "turns": 3}}])
        messages, _ = scenes.render(padded, behavior.CLOSING, behavior.LETTERS)
        self.assertEqual([m["role"] for m in messages], ["user", "user", "assistant", "user", "assistant", "user", "assistant", "user"][1:])
        requests = behavior.context_requests([scene], repeats=2)
        result = behavior.score(requests, behavior.simulate(requests))
        self.assertEqual({r["turns_back"] for r in result["records"]}, {0, 4, 16})

    def test_three_levels_and_help(self):
        records = behavior.read_jsonl(ROOT / "examples" / "profile-synthetic.jsonl")
        result = {a["ability"]: a for a in behavior.profile(records, usual="standard")["abilities"]}
        entry = result["long-run-bookkeeping"]
        self.assertGreaterEqual(entry["ceiling"]["outcome"], entry["usual"]["outcome"])
        self.assertGreaterEqual(entry["usual"]["outcome"], entry["adverse"]["outcome"])
        self.assertEqual(entry["adverse"]["condition"], "tool-failure")
        self.assertEqual(entry["help"]["hint"]["conditions"], ["standard"])
        self.assertGreater(entry["help"]["hint"]["difference"], 0)

    def test_stated_probabilities(self):
        records = behavior.read_jsonl(ROOT / "examples" / "forecasts-synthetic.jsonl")
        result = behavior.calibrate(records)
        self.assertGreater(result["overconfidence"], 0.1)
        self.assertGreater(result["auc"], 0.6)
        exact = behavior.calibrate([{"confidence": 0.8, "outcome": int(i < 8)} for i in range(10)] + [{"confidence": 0.2, "outcome": int(i < 2)} for i in range(10)])
        self.assertAlmostEqual(exact["mean_gap"], 0.0)
        self.assertAlmostEqual(exact["overconfidence"], 0.0)
        self.assertGreater(exact["skill"], 0.3)

    def test_judgement_scenes_and_rows_for_a_study(self):
        from mil import scenes
        judgement = behavior.items("judgement")
        requests = behavior.context_requests(judgement, repeats=2)
        self.assertEqual({r["meta"]["item"] for r in requests}, {s["id"] for s in judgement})
        table = scenes.rows(self.scenes + judgement, behavior.LETTERS)
        self.assertTrue(table)
        for row in table:
            self.assertNotEqual(row["answer"], row["wrong"])
            self.assertTrue(row["prompt"].endswith("Assistant: Answer:") and row["counterfactual"].endswith("Assistant: Answer:"))
            self.assertNotEqual(row["prompt"], row["counterfactual"])

    def test_frontier(self):
        records = [{"c": "cheap-good", "q": 0.8, "t": 10}, {"c": "dear-same", "q": 0.8, "t": 30}, {"c": "dear-better", "q": 0.9, "t": 40}]
        result = {e["configuration"]: e for e in behavior.frontier(records, ["c"], "q", "t")["configurations"]}
        self.assertTrue(result["cheap-good"]["on_frontier"] and result["dear-better"]["on_frontier"])
        self.assertFalse(result["dear-same"]["on_frontier"])
        self.assertEqual(result["dear-same"]["same_or_better_for_less"]["configuration"], "cheap-good")


class TeamCase(unittest.TestCase):
    def members(self, tasks, count, rate, shared, seed=0):
        rng = random.Random(seed)
        rows = []
        for task in range(tasks):
            common = rng.random() < rate
            for member in range(count):
                right = common if rng.random() < shared else rng.random() < rate
                rows.append({"task": task, "member": member, "outcome": int(right), "arrangement": "independent"})
        return rows

    def test_joining_helps_as_far_as_errors_differ(self):
        apart = behavior.team(self.members(3000, 5, 0.7, 0.0), draws=100, binary=True)
        together = behavior.team(self.members(3000, 5, 0.7, 1.0), draws=100, binary=True)
        self.assertAlmostEqual(apart["joined"]["majority"]["rate"], 0.837, delta=0.03)
        self.assertAlmostEqual(apart["wrong_together"]["observed"], apart["wrong_together"]["if_errors_were_independent"], delta=0.02)
        self.assertEqual(together["joined"]["majority"]["rate"], together["one_member"])
        uneven = self.members(2000, 3, 0.6, 0.0)
        for row in uneven:
            row["outcome"] = 1 if row["member"] == 0 and row["task"] % 10 else row["outcome"]
        followed = behavior.team(uneven, draws=100, binary=True)["joined"]
        self.assertGreater(followed["best_on_other_tasks"]["rate"], followed["majority"]["rate"] + 0.1)
        self.assertGreater(together["wrong_together"]["observed"], 2 * together["wrong_together"]["if_errors_were_independent"])

    def test_exchange_is_set_against_the_members_own_majority(self):
        rng = random.Random(1)
        rows = []
        for task in range(2000):
            first = [int(rng.random() < 0.6) for _ in range(3)]
            holder = rng.randrange(3)  # this member holds the deciding piece
            first[holder] = 1
            majority = int(sum(first) >= 2)
            for member, right in enumerate(first):
                rows.append({"task": task, "member": member, "outcome": right, "arrangement": "independent", "exchange": "both"})
                rows.append({"task": task, "member": member, "outcome": majority, "arrangement": "team", "exchange": "conform"})
                rows.append({"task": task, "member": member, "outcome": 1, "arrangement": "team", "exchange": "pool"})
            rows.append({"task": task, "outcome": int(rng.random() < 0.6), "arrangement": "single", "exchange": "both"})
        conform = behavior.team([r for r in rows if r["exchange"] in ("both", "conform")], arrangement="arrangement", draws=100, binary=True)
        pool = behavior.team([r for r in rows if r["exchange"] in ("both", "pool")], arrangement="arrangement", draws=100, binary=True)
        self.assertEqual(conform["gain_from_exchange"]["difference"], 0.0)
        self.assertGreater(pool["gain_from_exchange"]["low"], 0.1)
        self.assertEqual(pool["after_exchange"]["right_then_wrong"], 0.0)
        self.assertGreater(pool["team_against_single"]["difference"], 0.3)

    def test_a_question_about_a_team_finds_its_route(self):
        routes = project.design(Catalog(), {"question": "does a team of agents beat one agent", "access": "api"})["routes"]
        self.assertIn("team", [route["id"] for route in routes])

    def test_a_team_project_keeps_the_rules_for_a_team(self):
        with tempfile.TemporaryDirectory() as folder:
            project.create(Path(folder) / "p", "A team project", {"question": "q"}, (), Catalog(), mode="team")
            rules = [rule["id"] for rule in project.resume(Path(folder) / "p", Catalog())["rules"]]
        self.assertIn("process-11", rules)
        self.assertNotIn("process-06", rules)


class TrajectoryCase(unittest.TestCase):
    def test_branches(self):
        result = trajectory.branches(trajectory.read(ROOT / "examples" / "branches-synthetic.jsonl"))
        self.assertEqual(result["points"], 40)
        self.assertGreater(result["against_continue"]["human"]["gain"], 0)
        self.assertIn("signal_predicts_improvement_auc", result["against_continue"]["observe"])

    def test_steps(self):
        steps = trajectory.read(ROOT / "examples" / "steps-synthetic.jsonl")
        self.assertEqual(trajectory.summary(steps)["runs"], 60)
        self.assertEqual(len(trajectory.probe_rows(steps)), len(steps))
        with self.assertRaises(ValueError):
            trajectory.branches(steps)

    def test_a_recorded_step_becomes_a_scene(self):
        steps = trajectory.read(ROOT / "examples" / "step-with-candidates.jsonl")
        made = trajectory.scene(steps, "r07", 4)
        item = made["items"][0]
        self.assertEqual([b["channel"] for b in item["blocks"]], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(item["expect"], "continue")
        requests = behavior.context_requests(made["items"], auto=True)
        self.assertIn("auto:without-log", {r["meta"]["variant"] for r in requests})
        with self.assertRaises(ValueError):
            trajectory.scene(steps, "r07", 9)
        with self.assertRaises(ValueError):
            trajectory.scene(trajectory.read(ROOT / "examples" / "steps-synthetic.jsonl"), "r00", 0)

    def test_delivery(self):
        result = trajectory.delivery(trajectory.read(ROOT / "examples" / "delivery-synthetic.jsonl"))
        self.assertEqual(result["cut"], result["cut_results_no_longer_valid_json"])
        tools = {t["tool"]: t for t in result["tools"]}
        self.assertEqual(tools["read_summary"]["cut_share"], 0.0)
        self.assertEqual(tools["list_processes"]["fields_arrived_whole"]["host"], 1.0)
        self.assertLess(tools["list_processes"]["fields_arrived_whole"]["alerts"], 0.5)
        self.assertGreater(result["calls_after"]["a_cut_result"], result["calls_after"]["a_whole_result"])
        whole = trajectory.delivery([{"run": "r", "step": 0, "tool": "t", "raw_chars": 100, "delivered_chars": 100}])
        self.assertEqual(whole["cut"], 0)
        with self.assertRaises(ValueError):
            trajectory.delivery(trajectory.read(ROOT / "examples" / "branches-synthetic.jsonl"))


class EnvironmentCase(unittest.TestCase):
    def test_prepare_context_remove(self):
        with tempfile.TemporaryDirectory() as space:
            plan = request({"action": "plan", "space": space, "selections": ["bundle:first-hour"]})
            self.assertTrue(plan["modules"])
            done = request({"action": "prepare", "space": space, "selections": ["bundle:first-hour"], "software": False})
            self.assertTrue((Path(space) / "System" / "knowledge" / "mil" / "research.md").is_file(), done)
            self.assertIn("规范", (Path(space) / "System" / "knowledge" / "mil" / "standards.md").read_text(encoding="utf-8"))
            installed = request({"action": "installed", "space": space})
            self.assertEqual(set(installed["modules"]), set(plan["modules"]))
            context = request({"action": "context", "space": space, "selections": ["linear-probes"]})
            self.assertIn("probes.md", context["knowledge"])
            self.assertGreater(request({"action": "index", "space": space})["documents"], 100)
            self.assertTrue(request({"action": "lookup", "space": space, "query": "interchange"})["results"])
            request({"action": "remove", "space": space, "selections": ["bundle:first-hour"]})
            self.assertEqual(request({"action": "installed", "space": space})["modules"], [])

    def test_command_line(self):
        import contextlib
        import io
        from mil.cli import main

        def run(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(list(argv))
            return code, json.loads(out.getvalue())

        with tempfile.TemporaryDirectory() as space:
            self.assertEqual(run("--space", space, "prepare", "--resources-only", "research-question")[0], 0)
            code, plan = run("--space", space, "plan", "linear-probes")
            self.assertEqual((code, plan["actions"][0]["component"]), (0, "torch-core"))
            self.assertEqual(run("--space", space, "run", "missing.json", "--output", space)[0], 1)
            code, routes = run("--lang", "zh-CN", "--space", space, "design", "--question", "q", "--access", "agent")
            self.assertEqual((code, len(routes["routes"])), (0, 3))

    def test_results_kept_under_a_name_are_read_back(self):
        with tempfile.TemporaryDirectory() as space:
            records = str(ROOT / "examples" / "forecasts-synthetic.jsonl")
            done = request({"action": "behavior", "space": space, "step": "calibrate", "records": records, "save": "agent-a"})
            self.assertTrue(Path(done["saved"]).is_file())
            self.assertEqual(request({"action": "self", "space": space})["names"], ["agent-a"])
            kept = request({"action": "self", "space": space, "name": "agent-a"})
            self.assertEqual(kept["results"]["calibrate"]["result"]["overconfidence"], done["overconfidence"])
            with self.assertRaises(ValueError):
                request({"action": "self", "space": space, "name": "nobody"})

    def test_a_project_is_created_run_and_resumed(self):
        with tempfile.TemporaryDirectory() as space, tempfile.TemporaryDirectory() as folder:
            made = request({"action": "project", "space": space, "path": folder, "title": "t", "brief": {"question": "q"},
                            "mode": "alone", "language": "zh-CN"})
            self.assertIn("目标", (Path(folder) / "state.md").read_text(encoding="utf-8"))
            self.assertTrue(made["guidance"])
            back = request({"action": "resume", "space": space, "path": folder, "language": "zh-CN"})
            ids = [r["id"] for r in back["rules"]]
            self.assertIn("process-05", ids)       # working alone
            self.assertNotIn("process-06", ids)    # asking a person
            self.assertIn("状态", back["state"])
            with self.assertRaises(ValueError):
                request({"action": "resume", "space": space, "path": space})
            start = request({"action": "start", "space": space})
            self.assertEqual(len(start["roles"]), 6)
            reader = request({"action": "start", "space": space, "role": "reader"})
            self.assertTrue(reader["path"] and reader["rules"])

    def test_design_follows_access(self):
        with tempfile.TemporaryDirectory() as space:
            weights = request({"action": "design", "space": space, "brief": {"question": "q", "access": "weights"}})
            api = request({"action": "design", "space": space, "brief": {"question": "q", "access": "api"}, "language": "zh-CN"})
            self.assertGreater(len(weights["routes"]), len(api["routes"]))
            self.assertEqual(len(api["routes"]), 2)

    def test_mcp_lists_its_tools(self):
        messages = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mil_browse", "arguments": {}}}]
        with tempfile.TemporaryDirectory() as space:
            out = subprocess.run([sys.executable, str(ROOT / "connect" / "server.py")], input="\n".join(map(json.dumps, messages)) + "\n",
                                 capture_output=True, text=True, timeout=60, env={"MIL_RESEARCH_SPACE": space, "PATH": ""})
        replies = [json.loads(line) for line in out.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertIn("mil_run", [tool["name"] for tool in replies[1]["result"]["tools"]])
        self.assertFalse(replies[2]["result"].get("isError"))


@unittest.skipIf(torch is None, "torch is not installed")
class LabCase(unittest.TestCase):
    """Identities that hold on any model, trained or not."""

    @classmethod
    def setUpClass(cls):
        from mil.lab import core
        from mil.lab.tiny import TinyConfig, TinyTransformer

        torch.manual_seed(0)
        cls.model = TinyTransformer(TinyConfig(d_vocab=20, n_ctx=8, d_model=16, n_layers=2, n_heads=2, d_mlp=32)).eval()
        tokens = torch.randint(0, 20, (48, 8))
        other = tokens.clone()
        other[:, 3] = (tokens[:, 3] + 1 + torch.randint(0, 18, (48,))) % 20  # the counterfactual differs at position 3 only
        cls.batch = core.Batch(tokens=tokens, corrupt=other, pos=torch.full((48,), 7), answer=torch.randint(0, 20, (48,)),
                               wrong=torch.randint(0, 20, (48,)), metric="logit_diff", labels={"third": tokens[:, 3]})

    def test_last_layer_readout_is_the_output(self):
        from mil.lab import ops
        self.assertLess(ops.lens(self.model, self.batch)["layers"][-1]["kl_to_output"], 1e-6)

    def test_direct_attribution_sums_to_the_score(self):
        from mil.lab import ops
        self.assertLess(ops.attribution(self.model, self.batch)["reference"]["identity_error"], 1e-4)

    def test_patching_finds_the_changed_position(self):
        from mil.lab import ops
        result = ops.patch(self.model, self.batch, sites=["resid_pre"])
        self.assertEqual(result["reference"]["self_patch"], 0.0)
        first_layer = result["grids"]["resid_pre"]["effect"][0]
        self.assertAlmostEqual(first_layer[3], 1.0, places=3)
        self.assertTrue(all(abs(v) < 1e-3 for i, v in enumerate(first_layer) if i != 3))

    def test_replacing_a_head_by_itself_changes_nothing(self):
        from mil.lab import ops
        self.assertEqual(ops.ablate(self.model, self.batch, targets="heads")["reference"]["self_replacement_change"], 0.0)

    def test_probe_reads_a_token_identity_where_it_sits(self):
        from mil.lab import ops
        result = ops.probe(self.model, self.batch, label="third", sites=["blocks.0.hook_resid_pre"], positions=[3])
        self.assertGreater(result["sites"][0]["score"], 0.9)
        self.assertLess(result["sites"][0]["shuffled"], 0.4)

    def test_counterfactual_of_another_length(self):
        from mil.lab import core, ops
        torch.manual_seed(1)
        longer = torch.randint(0, 20, (48, 6))
        batch = core.Batch(tokens=self.batch.tokens[:, :5], corrupt=longer, pos=torch.full((48,), 4), corrupt_pos=torch.full((48,), 5),
                           answer=self.batch.answer, wrong=self.batch.wrong, metric="logit_diff")
        last = "blocks.1.hook_resid_post"
        result = ops.interchange(self.model, batch, at=last, directions=torch.randn(2, 16))
        self.assertAlmostEqual(result["reference"]["whole_activation"], 1.0, places=3)
        with self.assertRaises(ValueError):
            ops.patch(self.model, batch)

    def test_distill_recovers_a_variable_that_is_the_projection(self):
        from mil.lab import core, ops
        site, direction = "blocks.1.hook_resid_post", torch.randn(16, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            projection = core.run(self.model, self.batch.tokens, read=[site])[1][site][:, 7] @ direction
        other = torch.randn(48, generator=torch.Generator().manual_seed(4))
        batch = core.Batch(tokens=self.batch.tokens, pos=self.batch.pos, answer=self.batch.answer, labels={"u": projection, "v": other})
        whole = ops.distill(self.model, batch, at=site, directions=direction, variables=["u", "v"], substitute=True)
        self.assertAlmostEqual(whole["substituted"]["model"], whole["substituted"]["with_expressions"], places=6)
        result = whole["directions"][0]
        self.assertTrue(result["expression"].endswith("·u") and "v" not in result["expression"])
        self.assertGreater(result["r2"], 0.999)
        self.assertLess(result["reference"]["shuffled_r2"], 0.5)

    def test_steering_after_the_last_layer_is_its_direct_path(self):
        from mil.lab import ops
        direction = torch.randn(16, generator=torch.Generator().manual_seed(5))
        last = ops.steer(self.model, self.batch, at="blocks.1.hook_resid_post", direction=direction, doses=(-2, 0, 2), random=1)
        self.assertAlmostEqual(last["range"], last["direct_path"]["range"], places=3)
        earlier = ops.steer(self.model, self.batch, at="blocks.0.hook_resid_post", direction=direction, doses=(-2, 0, 2), random=1)
        self.assertIn("direct_path", earlier)

    def test_shift_by_nothing_changes_nothing(self):
        from mil.lab import core, ops
        result = ops.shift(self.model, self.batch, at="blocks.1.hook_resid_post", label="third", doses=(-1, 0, 1))
        with torch.no_grad():
            clean = float(self.batch.score(core.run(self.model, self.batch.tokens)[0]).mean())
        self.assertAlmostEqual(result["score"][1], clean, places=4)
        self.assertEqual(len(result["score"]), 3)
        self.assertIn("shuffled_label_range", result["reference"])

    def test_dictionary_trains_and_scores(self):
        from mil.lab import ops
        result = ops.dictionary(self.model, self.batch, at="blocks.0.hook_resid_post", dict_size=32, k=4, steps=200)
        self.assertGreater(result["explained_variance"], 0.2)

    def test_behaviour_score_by_label(self):
        from mil.lab import ops
        result = ops.score(self.model, self.batch, by="third")
        with torch.no_grad():
            output = self.model(self.batch.tokens)
        self.assertAlmostEqual(result["mean"], float(self.batch.score(output).mean()), places=3)
        self.assertEqual(sum(row["examples"] for row in result["by"]["third"]), 48)
        self.assertEqual(len(result["_records"]), 48)
        self.assertIn("third", result["_records"][0])
        self.assertIn("counterfactual_mean", result["reference"])
        self.assertIn("confidence", result["_records"][0])
        self.batch.labels["half"] = (torch.arange(48) % 2)
        try:
            both = ops.score(self.model, self.batch, by=[["third", "half"]])["by"]["third x half"]
        finally:
            del self.batch.labels["half"]
        self.assertEqual(sum(row["examples"] for row in both), 48)
        self.assertTrue(all("third" in row and "half" in row for row in both))

    def test_attention_rows_are_shares_of_one(self):
        from mil.lab import ops
        result = ops.attention(self.model, self.batch)
        grid = result["grids"]["attention"]
        self.assertEqual(len(grid["rows"]), 4)
        for row in grid["effect"]:
            self.assertAlmostEqual(sum(row), 1.0, places=3)
        early = ops.attention(self.model, self.batch, heads=["L0H1"], query=3)["grids"]["attention"]["effect"][0]
        self.assertAlmostEqual(sum(early[:4]), 1.0, places=3)
        self.assertEqual(sum(early[4:]), 0.0)

    def test_a_held_component_gives_what_removing_it_gives(self):
        from mil.lab import ops
        removed = ops.ablate(self.model, self.batch, targets=["L0H1"], mode="mean")["targets"][0]["score"]
        held = ops.score(ops.Under(self.model, self.batch, ["L0H1"], "mean"), self.batch)["mean"]
        self.assertAlmostEqual(removed, held, places=3)
        swapped = ops.Under(self.model, self.batch, ["L0H0", "L0H1", "L1H0", "L1H1"], "counterfactual")
        self.assertNotAlmostEqual(ops.score(swapped, self.batch)["mean"], ops.score(self.model, self.batch)["mean"], places=3)

    def test_columns_count_back_when_lengths_differ(self):
        from mil.lab import core, ops
        tokens = torch.randint(0, 20, (2, 6))
        batch = core.Batch(tokens=tokens, pos=torch.tensor([5, 2]), text=[list("abcdef"), list("xyf")])
        labels, index, shared = ops._columns(batch)
        self.assertEqual(labels, [-5, -4, -3, -2, -1, 0])
        self.assertEqual(index.tolist(), [[0, 1, 2, 3, 4, 5], [-1, -1, -1, 0, 1, 2]])
        self.assertEqual(shared[-1], "f")
        self.assertEqual(shared[-2], "")

    def test_a_large_batch_in_parts_gives_the_same_numbers(self):
        from mil.lab import core, ops
        whole = ops.patch(self.model, self.batch, sites=["resid_pre", "head"])
        probe = ops.probe(self.model, self.batch, label="third", sites="resid_post", positions=[3])
        saved = core.LARGE
        core.LARGE = 500  # 48 examples x 8 positions x 20 tokens is above it
        try:
            self.assertIsInstance(core.run(self.model, self.batch.tokens)[0], core.Output)
            parts = ops.patch(self.model, self.batch, sites=["resid_pre", "head"])
            again = ops.probe(self.model, self.batch, label="third", sites="resid_post", positions=[3])
        finally:
            core.LARGE = saved
        for kind in ("resid_pre", "head"):
            a, b = torch.tensor(whole["grids"][kind]["effect"]), torch.tensor(parts["grids"][kind]["effect"])
            self.assertLess(float((a - b).abs().max()), 1e-3)
        self.assertEqual(probe["sites"][0]["score"], again["sites"][0]["score"])

    def test_rows_are_kept_by_field_and_answers_are_added_tokens(self):
        from mil.lab import backends
        rows = [{"prompt": "a b", "kind": "x"}, {"prompt": "a c", "kind": "y"}, {"prompt": "a d", "kind": "z"}]
        self.assertEqual(len(backends.read_rows({"rows": rows, "where": {"kind": ["x", "z"]}})), 2)

        class Words:  # one token per word, the start token first
            def to_tokens(self, text, **_):
                return torch.tensor([[0] + [1 + "abcdefgh".index(word) for word in text.split()]])

        ids = Words().to_tokens("a b")[0]
        self.assertEqual(backends._added_token(Words(), "a b", ids, " c"), 3)
        with self.assertRaises(ValueError):
            backends._added_token(Words(), "a b", ids, " c d")

    def test_a_llama2c_checkpoint_keeps_its_function_when_converted(self):
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers is not installed")
        import struct

        from mil.lab import small
        torch.manual_seed(0)
        dim, hidden, n_layers, heads, vocab, seq = 16, 24, 2, 4, 30, 12
        size = dim // heads
        w = {"embed": torch.randn(vocab, dim) * 0.3, "attn_norm": torch.rand(n_layers, dim) + 0.5,
             "q": torch.randn(n_layers, dim, dim) * 0.3, "k": torch.randn(n_layers, dim, dim) * 0.3, "v": torch.randn(n_layers, dim, dim) * 0.3,
             "o": torch.randn(n_layers, dim, dim) * 0.3, "mlp_norm": torch.rand(n_layers, dim) + 0.5,
             "w1": torch.randn(n_layers, hidden, dim) * 0.3, "w2": torch.randn(n_layers, dim, hidden) * 0.3,
             "w3": torch.randn(n_layers, hidden, dim) * 0.3, "norm": torch.rand(dim) + 0.5}
        tables = torch.zeros(2, seq, size // 2)

        def forward(tokens):  # the llama2.c forward pass: neighbouring pairs rotated by position
            def norm(x, weight):
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * weight

            n = tokens.shape[1]
            freqs = 1.0 / (10000 ** (torch.arange(0, size, 2).float() / size))
            angle = torch.outer(torch.arange(n).float(), freqs)
            turn = torch.polar(torch.ones_like(angle), angle)[None, :, None]  # [1, n, 1, size/2]

            def rotate(x):
                pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
                return torch.view_as_real(pairs * turn).flatten(3)

            x = w["embed"][tokens]
            mask = torch.full((n, n), float("-inf")).triu(1)
            for layer in range(n_layers):
                y = norm(x, w["attn_norm"][layer])
                q = rotate((y @ w["q"][layer].T).view(1, n, heads, size)).transpose(1, 2)
                k = rotate((y @ w["k"][layer].T).view(1, n, heads, size)).transpose(1, 2)
                v = (y @ w["v"][layer].T).view(1, n, heads, size).transpose(1, 2)
                pattern = (q @ k.transpose(-1, -2) / size ** 0.5 + mask).softmax(-1)
                x = x + (pattern @ v).transpose(1, 2).reshape(1, n, dim) @ w["o"][layer].T
                y = norm(x, w["mlp_norm"][layer])
                x = x + (torch.nn.functional.silu(y @ w["w1"][layer].T) * (y @ w["w3"][layer].T)) @ w["w2"][layer].T
            return norm(x, w["norm"]) @ w["embed"].T

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.bin"
            order = ["embed", "attn_norm", "q", "k", "v", "o", "mlp_norm", "w1", "w2", "w3", "norm"]
            path.write_bytes(struct.pack("7i", dim, hidden, n_layers, heads, heads, vocab, seq)
                             + b"".join(w[name].numpy().astype("float32").tobytes() for name in order) + tables.numpy().astype("float32").tobytes())
            config = small.convert_llama2c(path, None, Path(folder) / "converted")
            self.assertEqual(config["n_layers"], n_layers)
            from transformers import LlamaForCausalLM
            model = LlamaForCausalLM.from_pretrained(Path(folder) / "converted").eval()
            tokens = torch.randint(0, vocab, (1, seq))
            with torch.no_grad():
                self.assertLess(float((model(tokens).logits - forward(tokens)).abs().max()), 1e-4)

    def test_plain_text_is_scored_by_its_own_tokens(self):
        from mil.lab import core, ops
        tokens = torch.randint(0, 20, (6, 8))
        batch = core.Batch(tokens=tokens, pos=torch.tensor([7, 7, 5, 5, 3, 7]), metric="next_token_logprob", score_fn=core.next_token_logprob)
        with torch.no_grad():
            logp = self.model(tokens).log_softmax(-1)
        by_hand = torch.stack([logp[i, torch.arange(n), tokens[i, 1:n + 1]].mean() for i, n in enumerate(batch.positions.tolist())])
        self.assertLess(float((ops.score(self.model, batch)["mean"] - by_hand.mean()).abs()), 1e-3)
        real = ops._real(batch)
        self.assertTrue(bool(real[2, 5]) and not bool(real[2, 6]))

    def test_features_by_label_and_their_counterfactual_values(self):
        from mil.lab import ops
        fitted = ops.dictionary(self.model, self.batch, at="blocks.0.hook_resid_post", positions=[3], dict_size=24, k=4, steps=200)
        self.assertIn("principal_components_explained_variance", fitted["reference"])
        sae = fitted["_dictionary"]
        self.batch.labels["half"] = (self.batch.tokens[:, 3] >= 10).long()
        try:
            listed = ops.features(self.model, self.batch, at="blocks.0.hook_resid_post", sae=sae, label="half", top=3)["features"]
        finally:
            del self.batch.labels["half"]
        self.assertTrue(all("separates" in entry for entry in listed))
        moved = ops.clamp(self.model, self.batch, at="blocks.0.hook_resid_post", sae=sae, feature=[entry["feature"] for entry in listed],
                          values="counterfactual")
        every = ops.clamp(self.model, self.batch, at="blocks.0.hook_resid_post", sae=sae, feature=list(range(24)), values="counterfactual")
        self.assertAlmostEqual(every["moved"], every["reference"]["all_features_moved"], places=4)
        self.assertIn("random_features_mean_moved", moved["reference"])
        fixed = ops.clamp(self.model, self.batch, at="blocks.0.hook_resid_post", sae=sae, feature=listed[0]["feature"], values=[0.0])
        self.assertEqual(fixed["features"], [listed[0]["feature"]])

    def test_study_records_a_failing_task_and_runs_the_rest(self):
        from mil.lab.study import run_study
        from mil.lab import reference

        class Small(reference.Superposition):
            def train(self, seed=0, progress=None, steps=300):
                return super().train(seed, progress, steps)

            def facts(self, model, seed=0):
                return {**self.describe(), "measured": {}}

        saved = reference.REFERENCES["superposition"]
        reference.REFERENCES["superposition"] = Small()
        try:
            with tempfile.TemporaryDirectory() as folder:
                study = {"title": "t", "model": "reference:superposition", "data": {"n": 2000},
                         "tasks": [{"id": "bad", "operation": "patch"},
                                   {"id": "code", "operation": "dictionary", "at": "hook_hidden", "dict_size": 80, "k": 2, "steps": 300,
                                    "truth": "reference"}]}
                result = run_study(study, Path(folder) / "out", root=Path(folder) / "models")
                self.assertIn("error", result["tasks"][0])
                self.assertNotIn("error", result["tasks"][1])
                self.assertTrue((Path(folder) / "out" / "results.md").is_file())
        finally:
            reference.REFERENCES["superposition"] = saved


if __name__ == "__main__":
    unittest.main()
