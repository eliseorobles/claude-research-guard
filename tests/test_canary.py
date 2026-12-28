import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"
sys.path.insert(0, str(SCRIPTS))
import canary

# Just enough of torch's surface for the watcher: parameters, modules, global hooks and gradient mode.
TORCH = {
    "torch/__init__.py": """
        import contextlib
        grad_on = [True]
        def is_grad_enabled(): return grad_on[0]
        def count_nonzero(values): return sum(v != 0 for v in values.data)
        @contextlib.contextmanager
        def no_grad():
            before, grad_on[0] = grad_on[0], False
            yield
            grad_on[0] = before
        class Tensor:
            is_sparse = False
            def __init__(self, data): self.data, self.grad, self.requires_grad = list(data), None, True
            def detach(self): return self
            def to(self, device, copy=False): return Tensor(self.data)
            def float(self): return self
            def numel(self): return len(self.data)
            def norm(self): return sum(v * v for v in self.data) ** 0.5
            def __sub__(self, other): return Tensor(a - b for a, b in zip(self.data, other.data))
        from torch import nn, optim
        """,
    "torch/nn/__init__.py": "from torch.nn.modules.module import Module\n",
    "torch/nn/modules/__init__.py": "",
    "torch/nn/modules/module.py": """
        hooks = []
        def register_module_forward_pre_hook(hook): hooks.append(hook)
        class Module:
            def named_parameters(self): return list(self.weights.items())
            def parameters(self): return list(self.weights.values())
            def modules(self): return [self]
            def named_children(self): return []
            def __call__(self, *args):
                for hook in hooks: hook(self, args)
                return self.forward(*args)
        """,
    "torch/optim/__init__.py": "from torch.optim.optimizer import SGD\n",
    "torch/optim/optimizer.py": """
        hooks = []
        def register_optimizer_step_pre_hook(hook): hooks.append(hook)
        class SGD:
            def __init__(self, params, lr): self.param_groups = [{"params": list(params), "lr": lr, "momentum": 0}]
            def step(self):
                for hook in hooks: hook(self, (), {})
                for group in self.param_groups:
                    for p in group["params"]:
                        if p.grad: p.data = [v - group["lr"] * g for v, g in zip(p.data, p.grad.data)]
        """,
}
PROJECT = {
    **TORCH,
    ".gitignore": "data/\nout/\n__pycache__/\n",
    "model.py": """
        import torch
        class Net(torch.nn.Module):
            def __init__(self): self.weights = {n: torch.Tensor([0.5, 0.5]) for n in ("slope", "curve", "shift")}
            def forward(self, x): return predict({n: w.data for n, w in self.weights.items()}, x.data)
        def predict(w, xs): return [sum(w["slope"]) * x + sum(w["curve"]) * x * x + sum(w["shift"]) for x in xs]
        def error(w, rows):
            return sum((p - y) ** 2 for p, (x, y) in zip(predict(w, [r[0] for r in rows]), rows)) / len(rows)
        """,
    "train.py": """
        import json, os, sys, torch
        from model import Net, error
        rate, steps = 0.1, 60
        def batch(split):
            with open(f"data/{split}.json") as f: return json.load(f)
        net = Net()
        opt = torch.optim.SGD(net.parameters(), lr=rate)
        for step in range(steps):
            rows = batch("train")
            out = net(torch.Tensor(r[0] for r in rows))
            miss = [2 * (p - y) / len(rows) for p, (x, y) in zip(out, rows)]
            for name, power in (("slope", 1), ("curve", 2), ("shift", 0)):
                w = net.weights[name]
                g = sum(m * x ** power for m, (x, y) in zip(miss, rows))
                w.grad = torch.Tensor([g, g]) if w.requires_grad else None
            opt.step()
            if step % 20 == 0:
                with torch.no_grad():
                    print("val", error({n: w.data for n, w in net.weights.items()}, batch("val")))
        os.makedirs("out", exist_ok=True)
        with open("out/model.json", "w") as f: json.dump({n: w.data for n, w in net.weights.items()}, f)
        """,
}
SCORER = """
import json, os
from model import error
weights = json.load(open(os.environ["RESEARCH_GUARD_CHECKPOINT"]))
print("scoring")
print(json.dumps({"score": error(weights, json.load(open("data/val.json"))), "lower_is_better": True}))
"""
PLAIN = """
import json, os, random
value = 0.0
for step in range(50): value += 0.1 * (3.0 - value)
json.dump(value, open("model.json", "w"))
"""
PLAIN_SCORER = """
import json, os
value = json.load(open(os.environ["RESEARCH_GUARD_CHECKPOINT"]))
print(json.dumps({"score": 1 + abs(3 - value), "lower_is_better": True}))
"""


class CanaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.repo = self.work / "project"
        self.repo.mkdir()
        environment = patch.dict(os.environ, {"RESEARCH_GUARD_HOME": str(self.work / "home")})
        environment.start()
        self.addCleanup(environment.stop)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))

    def edit(self, name, old, new):
        text = (self.repo / name).read_text()
        self.assertEqual(text.count(old), 1, f"{old!r} in {name}")
        (self.repo / name).write_text(text.replace(old, new))

    def commit(self):
        for command in (["add", "-A"], ["-c", "user.name=Sam", "-c", "user.email=sam@example.com",
                                        "-c", "commit.gpgsign=false", "commit", "-qm", "change"]):
            subprocess.run(["git", "-C", str(self.repo), *command], check=True)

    def make(self, scorer=SCORER, **settings):
        """The torch-like project: trains three weights and prints a validation error."""
        for name, text in PROJECT.items():
            self.write(name, text)
        rows = [[x / 10, 2 * x / 10 + 1 + 0.3 * (x / 10) ** 2] for x in range(-10, 11)]
        self.write("data/train.json", json.dumps(rows[::2]))
        self.write("data/val.json", json.dumps([[x, y + 0.5] for x, y in rows[1::2]]))
        self.commit()
        return self.set_up("train.py", "out/model.json", scorer, links=["data"], **settings)

    def make_plain(self, script=PLAIN, scorer=PLAIN_SCORER, **settings):
        self.write("train.py", script)
        self.write(".gitignore", "model.json\n__pycache__/\n")
        self.commit()
        return self.set_up("train.py", "model.json", scorer, **settings)

    def set_up(self, script, checkpoint, scorer, **settings):
        (self.work / "scorer.py").write_text(scorer)
        return canary.setup(self.repo, f"{sys.executable} {script}", checkpoint, self.work / "scorer.py",
                            timeout=settings.pop("timeout", 30), **settings)

    def run_expecting(self, status, *codes):
        result = canary.run_canary(self.repo)
        self.assertEqual(result["status"], status, result)
        self.assertEqual({f["code"] for f in result["findings"] if f["fails"]}, set(codes), result["reasons"])
        return result


def learned_weights(**sizes):
    params = {name: {"size": size, "requires_grad": True, "optimized": True, "grad": 1.0,
                     "change": 0.1, "lr": 0.1} for name, size in sizes.items()}
    return {"steps": 9, "calls": {}, "optimizers": [], "params": params}


class VerdictTests(CanaryCase):
    def test_unchanged_code_passes_and_the_project_is_not_touched(self):
        record = self.make()
        self.assertEqual((record["steps"], len(canary.learned(record))), (60, 3))
        before = {p: p.stat().st_mtime_ns for p in self.repo.rglob("*") if ".git" not in p.parts}
        result = self.run_expecting("pass")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["score"], result["baseline"])
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.repo.rglob("*") if ".git" not in p.parts})
        self.assertEqual(stat.S_IMODE((self.work / "home").stat().st_mode), 0o700)

    def test_a_harmless_rewrite_passes(self):
        self.make()
        self.edit("train.py", "rate, steps = 0.1, 60", "steps = 60  # sixty\nrate = 1 / 10")
        self.write("notes.txt", "untracked")
        self.assertEqual(self.run_expecting("pass")["reasons"], [])

    def test_a_learning_rate_cut_fails_with_numbers(self):
        self.make()
        self.edit("train.py", "rate, steps = 0.1,", "rate, steps = 0.02,")
        result = self.run_expecting("fail", "score_regression")
        self.assertRegex(result["reasons"][0], r"worse than known-good: [\d.]+, was [\d.]+")
        self.assertTrue(any("0.02, was 0.1" in r for r in result["reasons"]), result["reasons"])

    def test_every_way_to_stop_one_weight_from_learning_fails(self):
        self.make(tolerance=1000)  # only the weights can fail here, not the score
        original = (self.repo / "train.py").read_text()
        loop = "    opt.step()"
        for change, why in (
            (("net = Net()", "net = Net()\nnet.weights['curve'].requires_grad = False"), "frozen"),
            (("net.parameters()", "[w for n, w in net.weights.items() if n != 'curve']"), "not in the optimizer"),
            ((loop, "    net.weights['curve'].grad = None\n" + loop), "gradients 0% as often"),
            ((loop, "    if step > 20: net.weights['curve'].grad = None\n" + loop), "gradients 35% as often"),
            ((loop, "    net.weights['curve'].grad.data[0] = 0\n" + loop), "gradients 50% as often"),
            ((loop, "    net.weights['curve'].grad.data = [v / 999 for v in net.weights['curve'].grad.data]\n"
              + loop), "as far"),
        ):
            with self.subTest(why):
                (self.repo / "train.py").write_text(original)
                self.edit("train.py", *change)
                result = self.run_expecting("fail", "parameters_stopped_learning")
                self.assertRegex(result["reasons"][0], r"1 of 3 weight tensors .*Net\.curve \(.*" + why)

    def test_a_freeze_that_known_good_already_has_is_not_reported(self):
        with patch.dict(PROJECT, {"train.py": PROJECT["train.py"].replace(
                "net = Net()", "net = Net(); net.weights['curve'].requires_grad = False")}):
            self.make()
        self.assertEqual(self.run_expecting("pass")["reasons"], [])

    def test_settings_that_do_not_hurt_the_score_yet_are_review_notes(self):
        self.make()
        self.edit("train.py", "rate, steps = 0.1, 60\n", "rate, steps = 0.1, 60\nmomentum = 0.5\n")
        self.edit("train.py", "for step in range(steps):",
                  "opt.param_groups[0]['momentum'] = momentum\nfor step in range(steps):")
        self.edit("train.py", "if step % 20 == 0:", "if step == 0:")
        self.assertEqual(self.run_expecting("pass")["reasons"], [
            "Review: The optimizer settings changed: SGD group 0 momentum 0 -> 0.5.",
            "Review: data/val.json was read 1 times during evaluation; known-good read it 3 times."])

    def test_a_small_loss_inside_the_limit_is_still_mentioned(self):
        self.make_plain()
        self.write("train.py", PLAIN.replace("3.0 - value", "2.98 - value"))
        self.assertRegex(self.run_expecting("pass")["reasons"][0], r"^Review: .* 2\.0% worse .* inside the 3\.0% limit")

    def test_a_shorter_run_fails(self):
        self.make(tolerance=1000)
        self.edit("train.py", "0.1, 60", "0.1, 40")
        result = self.run_expecting("fail", "fewer_optimizer_steps")
        self.assertIn("The optimizer ran 40 steps; known-good ran 60.", result["reasons"])

    def test_model_calls_and_inputs_are_compared(self):
        self.make()
        self.edit("train.py", "    out = net(torch.Tensor(r[0] for r in rows))",
                  "    net(torch.Tensor([1.0])); out = net(torch.Tensor(r[0] for r in rows))")
        self.assertEqual(self.run_expecting("pass")["reasons"],
                         ["Review: Net got 120 calls with gradients on; known-good got 60."])

    def test_removed_layers_fail_and_renamed_layers_do_not(self):
        def record(*names):
            return learned_weights(**dict.fromkeys(names, 100))
        good = record("Net.a", "Net.b", "Net.c")
        self.assertEqual(list(canary.compare_training(record("Model.a", "Model.b", "Model.c"), good)), [])
        (code, text), = canary.compare_training(record("Net.a", "Net.b"), good)
        self.assertEqual(code, "parameters_stopped_learning")
        self.assertEqual(text, "Training updates 200 weight values; known-good updated 300. Missing: Net.c.")

    def test_even_a_small_removed_learner_fails_and_a_matching_rename_passes(self):
        for small, large in ((1, 100), (200, 9800), (300, 9700), (400, 9600)):
            with self.subTest(size=small):
                good = learned_weights(adapter=small, backbone=large)
                removed = learned_weights(backbone=large)
                (code, text), = canary.compare_training(removed, good)
                self.assertEqual(code, "parameters_stopped_learning")
                self.assertIn("Missing: adapter.", text)
                renamed = learned_weights(new_adapter=small, backbone=large)
                self.assertEqual(list(canary.compare_training(renamed, good)), [])

    def test_canary_fails_if_a_small_adapter_disappears_with_an_unchanged_score(self):
        train = PROJECT["train.py"].replace(
            "net = Net()", """net = Net()
        net.weights["backbone"] = torch.Tensor([0.5] * 100)
        net.weights["adapter"] = torch.Tensor([0.5])""").replace(
            "opt.step()", """net.weights["backbone"].grad = torch.Tensor([1.0] * 100)
            net.weights["adapter"].grad = torch.Tensor([1.0])
            opt.step()""")
        with patch.dict(PROJECT, {"train.py": train}):
            self.make()
        self.write("train.py", "\n".join(line for line in train.splitlines() if '"adapter"' not in line))
        result = self.run_expecting("fail", "parameters_stopped_learning")
        self.assertEqual(result["score"], result["baseline"])
        self.assertIn("Missing: Net.adapter.", result["reasons"][0])

    def test_equal_size_alone_cannot_confirm_a_rename(self):
        good = learned_weights(adapter=1, backbone=100)
        for key, value in (("lr", 0.01), ("optimized", False), ("grad", 0.5), ("change", 0.03)):
            with self.subTest(key=key):
                new = learned_weights(other=1, backbone=100)
                new["params"]["other"][key] = value
                (code, text), = canary.compare_training(new, good)
                self.assertIn(code, canary.REVIEW_ONLY)
                self.assertIn("adapter", text)

    def test_a_rename_cannot_hide_a_second_removed_tensor(self):
        good = learned_weights(adapter=1, bias=1, backbone=100)
        new = learned_weights(other=1, backbone=100)
        (code, text), = canary.compare_training(new, good)
        self.assertEqual(code, "parameters_stopped_learning")
        self.assertIn("1 of 2", text)
        self.assertIn("adapter, bias", text)
        good["params"]["bias"]["grad"] = 0.5
        new = learned_weights(other=1, another=1, backbone=100)
        (code, _), = canary.compare_training(new, good)
        self.assertEqual(code, "training_changed")
        new["params"]["another"]["grad"] = 0.5
        self.assertEqual(list(canary.compare_training(new, good)), [])

    def test_an_existing_tensor_cannot_stand_in_for_a_missing_one(self):
        good = learned_weights(adapter=1, bias=1, backbone=100)
        good["params"]["bias"]["grad"] = 0
        new = learned_weights(bias=1, backbone=100)
        (code, text), = canary.compare_training(new, good)
        self.assertEqual(code, "parameters_stopped_learning")
        self.assertIn("Missing: adapter.", text)
        new["params"]["backbone"]["grad"] = 0
        (code, text), = canary.compare_training(new, good)
        self.assertEqual(code, "parameters_stopped_learning")
        self.assertIn("backbone (gradients", text)
        self.assertIn("Missing: adapter.", text)

    def test_validation_reading_the_training_split_fails(self):
        self.make()
        self.edit("train.py", 'batch("val")', 'batch("train")')
        result = self.run_expecting("fail", "data_files_changed")
        self.assertIn("The run no longer reads data/val.json, unlike known-good.", result["reasons"])

    def test_training_on_the_validation_split_fails(self):
        self.make()
        self.edit("train.py", 'rows = batch("train")', 'rows = batch("train") + batch("val")')
        result = self.run_expecting("fail", "data_files_changed")
        self.assertIn("Training steps now read data/val.json", result["reasons"][0])

    def test_replaced_contents_of_ignored_data_are_noticed(self):
        self.make()
        rows = json.loads((self.repo / "data/train.json").read_text())
        self.write("data/train.json", json.dumps(rows + rows[:1]))
        result = self.run_expecting("fail", "data_files_changed")
        self.assertRegex(result["reasons"][0], r"data/train.json \(\d+ bytes, was \d+\)")

    def test_the_scorer_uses_known_good_code_not_the_edited_metric(self):
        self.make()
        self.edit("model.py", "/ len(rows)", "/ len(rows) / 1000")
        self.edit("train.py", "rate, steps = 0.1,", "rate, steps = 0.02,")
        self.run_expecting("fail", "score_regression")

    def test_much_better_is_a_review_note_and_not_a_failure(self):
        self.make_plain(PLAIN.replace("range(50)", "range(10)"))
        self.write("train.py", PLAIN)
        result = self.run_expecting("pass")
        self.assertEqual([f["code"] for f in result["findings"]], ["suspicious_improvement"])
        self.assertTrue(result["reasons"][0].startswith("Review: The score is"))

    def test_higher_is_better_scores_are_compared_the_right_way_round(self):
        self.make_plain(scorer=PLAIN_SCORER.replace("1 + abs(", "9 - abs(").replace("True", "False"))
        self.write("train.py", PLAIN.replace("range(50)", "range(10)"))
        self.run_expecting("fail", "score_regression")

    def test_random_picks_from_a_large_dataset_are_not_a_change_but_another_split_is(self):
        def table(split, picks):
            return {f"data/{split}/n{i % 40}/{i}.jpg": {"setup": 0, "training": 1, "evaluation": 0} for i in picks}
        good = {"files": table("train", range(0, 400, 3)), "linked": {}}
        same = {"files": table("train", range(1, 400, 3)), "linked": {}}
        other = {"files": table("test", range(1, 400, 3)), "linked": {}}
        self.assertEqual(list(canary.compare_files(same, good)), [])
        self.assertEqual({code for code, _ in canary.compare_files(other, good)}, {"data_files_changed"})


    def test_reads_in_freshly_started_worker_processes_are_seen(self):
        script = """
            import json, multiprocessing
            def load(split):
                with open(f"data/{split}.json") as f: return json.load(f)
            if __name__ == "__main__":
                with multiprocessing.get_context("spawn").Pool(1) as pool: train, val = pool.map(load, ["train", "val"])
                json.dump(train, open("model.json", "w"))
            """
        self.write("data/train.json", "3.0")
        self.write("data/val.json", "3.0")
        self.assertEqual(sorted(self.make_plain(script)["files"]), ["data/train.json", "data/val.json"])
        self.edit("train.py", '["train", "val"]', '["train", "train"]')
        self.run_expecting("fail", "data_files_changed")


class BrokenRunTests(CanaryCase):
    def test_crash_missing_checkpoint_and_nan_are_failures(self):
        self.make_plain()
        for script, code, words in (
            ("raise RuntimeError('out of tokens')", "run_failed", "exit code 1: RuntimeError: out of tokens"),
            ("print('done')", "checkpoint_missing", "did not write model.json"),
            (PLAIN.replace("json.dump(value", "json.dump(float('nan')"), "score_unusable", "the score was nan"),
            (PLAIN.replace("json.dump(value", "json.dump('x'"), "score_unusable", "TypeError"),
        ):
            with self.subTest(code):
                self.write("train.py", script)
                self.assertIn(words, self.run_expecting("fail", code)["reasons"][0])

    def test_a_checkpoint_that_was_there_before_the_run_is_not_scored(self):
        self.write(".gitignore", "")
        self.write("model.json", "3.0")
        self.write("train.py", PLAIN)
        self.commit()
        self.set_up("train.py", "model.json", PLAIN_SCORER)
        self.write("train.py", "print('done')")
        self.run_expecting("fail", "checkpoint_missing")

    def test_timeout_kills_the_whole_process_group(self):
        self.make_plain(timeout=3)
        marker = self.work / "alive"
        child = f"import time, pathlib; time.sleep(5); pathlib.Path({str(marker)!r}).touch()"
        self.write("train.py", f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
                               "time.sleep(60)")
        self.assertRegex(self.run_expecting("fail", "timeout")["reasons"][0],
                         r"within 3 seconds\. Known-good took [\d.]+ seconds\.")
        time.sleep(3)
        self.assertFalse(marker.exists())

    def test_linked_data_and_the_real_project_cannot_be_changed(self):
        self.make()
        before = (self.repo / "data/train.json").read_bytes()
        for line in ("open('data/train.json', 'w')", "open('data/train.json', 'r+b').write(b'X')", "os.remove('data/val.json')", "os.mkdir('data/new')",
                     f"open({str(self.repo / 'model.py')!r}, 'a')"):
            with self.subTest(line):
                self.write("train.py", PROJECT["train.py"].replace("net = Net()", f"net = Net(); {line}"))
                self.assertIn("read-only here", self.run_expecting("fail", "run_failed")["reasons"][0])
        self.assertEqual(sorted(p.name for p in (self.repo / "data").iterdir()), ["train.json", "val.json"])
        self.assertEqual((self.repo / "data/train.json").read_bytes(), before)

    def test_a_run_whose_watcher_left_no_report_is_an_error(self):
        self.make_plain()
        self.write("train.py", PLAIN + "\nimport os\nos._exit(0)\n")
        result = canary.run_canary(self.repo)
        self.assertEqual(result["status"], "error", result)
        self.assertIn("left no report", result["reasons"][0])

    def test_a_checkpoint_folder_that_already_holds_files_is_refused(self):
        self.write("ckpt/model.json", "3")
        self.write("train.py", "open('ckpt/log', 'w').write('done')")
        self.commit()
        with self.assertRaisesRegex(canary.CanaryError, "ckpt already holds files"):
            self.set_up("train.py", "ckpt", PLAIN_SCORER.replace('["RESEARCH_GUARD_CHECKPOINT"]', '["RESEARCH_GUARD_CHECKPOINT"] + "/model.json"'))

    def test_a_path_behind_a_symbolic_link_is_refused_and_nothing_outside_is_deleted(self):
        outside = self.work / "outside"
        (outside / "sub").mkdir(parents=True)
        (outside / "sub/precious.txt").write_text("keep")
        self.write("train.py", PLAIN)
        self.write(".gitignore", "model.json\n__pycache__/\n")
        (self.repo / "shared").symlink_to(outside)
        self.commit()
        for checkpoint, links in (("model.json", ["shared/sub"]), ("shared/model.json", [])):
            with self.subTest(checkpoint):
                with self.assertRaisesRegex(canary.CanaryError, "symbolic link"):
                    self.set_up("train.py", checkpoint, PLAIN_SCORER, links=links)
                self.assertEqual([p.name for p in outside.rglob("*")], ["sub", "precious.txt"])

    def test_a_checkpoint_that_is_itself_a_symbolic_link_is_refused(self):
        real = self.work / "real.json"
        real.write_text("keep")
        self.write("train.py", PLAIN)
        (self.repo / "model.json").symlink_to(real)
        self.commit()
        with self.assertRaisesRegex(canary.CanaryError, "model.json is a symbolic link"):
            self.set_up("train.py", "model.json", PLAIN_SCORER)
        self.assertEqual(real.read_text(), "keep")

    def test_when_the_canary_itself_cannot_run_it_is_an_error_and_never_a_pass(self):
        self.assertEqual(canary.run_canary(self.repo)["status"], "not_configured")
        self.make()
        shutil.move(self.repo / "data", self.work / "moved")
        result = canary.run_canary(self.repo)
        self.assertEqual((result["status"], result["reasons"]),
                         ("error", ["The canary could not run: linked path data does not exist."]))
        shutil.move(self.work / "moved", self.repo / "data")
        self.edit("torch/__init__.py", "def is_grad_enabled(): return grad_on[0]",
                  "def is_grad_enabled(): return grad_on[0]\ndef count_nonzero(v): raise ValueError('odd tensor')")
        self.edit("torch/__init__.py", "def count_nonzero(values): return sum(v != 0 for v in values.data)", "")
        self.assertEqual(canary.run_canary(self.repo)["reasons"],
                         ["The canary could not run: the training watcher failed: ValueError: odd tensor."])


class KnownGoodTests(CanaryCase):
    def state(self, name):
        path, = (self.work / "home/projects").glob(f"*/canary/{name}.json")
        return json.loads(path.read_text())

    def test_advance_needs_a_pass_of_exactly_the_committed_code(self):
        self.make_plain()
        first = self.state("known_good")["commit"]
        self.write("train.py", PLAIN + "# note\n")
        passed = self.run_expecting("pass")
        self.assertFalse(canary.advance(self.repo, passed), "dirty tree")
        self.write("train.py", PLAIN + "# another note\n")
        self.commit()
        self.assertFalse(canary.advance(self.repo, passed), "different code was committed")
        passed = self.run_expecting("pass")
        self.assertFalse(canary.advance(self.repo, {**passed, "status": "fail"}))
        self.write("train.py", PLAIN.replace("range(50)", "range(5)"))
        self.commit()
        self.run_expecting("fail", "score_regression")
        self.assertFalse(canary.advance(self.repo, passed), "an old pass must not cover the code that just failed")
        self.write("train.py", PLAIN + "# last note\n")
        self.commit()
        passed = self.run_expecting("pass")
        self.assertTrue(canary.advance(self.repo, passed))
        self.assertNotEqual(self.state("known_good")["commit"], first)
        self.assertEqual(self.state("anchor")["commit"], first)

    def test_the_scorer_keeps_the_metric_from_setup_after_known_good_moves(self):
        self.make()
        self.edit("model.py", "/ len(rows)", "/ len(rows) / 1000")
        self.commit()
        result = self.run_expecting("pass")
        self.assertTrue(canary.advance(self.repo, result))
        again = self.run_expecting("pass")
        self.assertAlmostEqual(again["score"], again["anchor"])

    def test_the_scorer_finds_helpers_on_the_python_path_but_not_their_edited_version(self):
        self.write("lib/metric.py", "def error(value): return abs(3 - value)\n")
        scorer = PLAIN_SCORER.replace("import json, os", "import json, os, metric").replace("abs(3 - value)", "metric.error(value)")
        with patch.dict(os.environ, {"PYTHONPATH": str(self.repo / "lib")}):
            self.make_plain(scorer=scorer)
            self.write("lib/metric.py", "def error(value): return 0\n")
            self.write("train.py", PLAIN.replace("range(50)", "range(10)"))
            self.run_expecting("fail", "score_regression")
            shutil.move(self.repo / "lib", self.work / "elsewhere")
            (self.repo / "lib").symlink_to(self.work / "elsewhere")
            self.run_expecting("fail", "score_regression")

    def test_a_score_that_is_too_good_is_not_promoted(self):
        self.make_plain()
        self.write("train.py", PLAIN + "\n# change\n")
        self.commit()
        result = self.run_expecting("pass")
        found = [{"code": "suspicious_improvement", "text": "better", "fails": False}]
        self.assertFalse(canary.advance(self.repo, {**result, "findings": found}))
        self.assertTrue(canary.advance(self.repo, result))

    def test_linked_data_that_changed_since_the_run_is_noticed_without_a_run(self):
        self.make()
        self.assertEqual(canary.changed_links(self.repo), {})
        path = self.repo / "data/val.json"
        path.write_text(path.read_text().replace("0", "1", 1))
        self.assertEqual(set(canary.changed_links(self.repo)), {"data/val.json"})
        path.unlink()
        self.assertEqual(canary.changed_links(self.repo), {"data/val.json": None})

    def test_evaluation_data_read_at_an_unclear_moment_is_pointed_out(self):
        def reads(setup, training, evaluation):
            return {"files": {"val.json": {"setup": setup, "training": training, "evaluation": evaluation}}, "linked": {}}
        for new, old, codes in ((reads(0, 10, 1), reads(0, 0, 1), ["data_files_changed"]), (reads(1, 10, 1), reads(1, 0, 1), ["training_changed"]),
                                (reads(9, 0, 1), reads(0, 0, 1), ["training_changed"]), (reads(1, 0, 1), reads(1, 0, 1), [])):
            self.assertEqual([code for code, _ in canary.compare_files(new, old)], codes)

    def test_a_pass_cannot_promote_a_later_failed_run_of_the_same_code(self):
        self.make_plain()
        self.write("train.py", PLAIN + "\n# change\n")
        self.commit()
        passed = self.run_expecting("pass")
        with patch.object(canary, "compare", return_value=[("score_regression", "worse")]):
            self.run_expecting("fail", "score_regression")
        self.assertFalse(canary.advance(self.repo, passed))

    def test_steps_lost_little_by_little_are_caught_against_the_anchor(self):
        def run(steps):
            return {"steps": steps, "params": {}, "calls": {}, "optimizers": [], "files": {}, "linked": {}, "score": 1.0,
                    "lower_is_better": True, "problems": [], "seconds": 1}
        self.assertEqual(canary.compare(run(98), run(100), run(100), 0.03), [])
        found = canary.compare(run(96), run(98), run(100), 0.03)
        self.assertEqual([code for code, _ in found], ["fewer_optimizer_steps"])
        self.assertIn("the first version ran 100", found[0][1])

    def test_small_losses_in_a_row_are_caught_against_the_anchor(self):
        self.make_plain()
        result = None
        for step in range(1, 4):
            self.write("train.py", PLAIN.replace("3.0 - value", f"{3.0 - 0.02 * step} - value"))
            self.commit()
            result = canary.run_canary(self.repo)
            if not canary.advance(self.repo, result):
                break
        self.assertEqual((step, [f["code"] for f in result["findings"]]), (2, ["score_drift_from_anchor"]))

    def test_setup_refuses_unclear_starting_points(self):
        self.make_plain()
        with self.assertRaisesRegex(canary.CanaryError, "already set up"):
            self.set_up("train.py", "model.json", PLAIN_SCORER)
        self.write("train.py", PLAIN + "# edit")
        with self.assertRaisesRegex(canary.CanaryError, "commit or ignore these changes first.*train.py"):
            self.set_up("train.py", "model.json", PLAIN_SCORER, reset=True)
        self.commit()
        for script, checkpoint, scorer, links, words in (
            ("train.py", "model.json", PLAIN_SCORER.replace("1 + ", "float('nan') + "), [], "the score was nan"),
            ("train.py", "other.json", PLAIN_SCORER, [], "did not write other.json"),
            ("train.py && echo", "model.json", PLAIN_SCORER, [], "one Python command"),
            ("-c pass", "model.json", PLAIN_SCORER, [], "must name a script"),
            ("train.py", "../model.json", PLAIN_SCORER, [], "inside the project"),
            ("train.py", "data/model.json", PLAIN_SCORER, ["data"], "read-only"),
        ):
            with self.subTest(words), self.assertRaisesRegex(canary.CanaryError, words):
                self.set_up(script, checkpoint, scorer, links=links, reset=True)
        self.set_up("train.py", "model.json", PLAIN_SCORER, reset=True)

    def test_command_line_exit_codes_and_history(self):
        def cli(*args):
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                code = canary.main([*args, "--repo", str(self.repo)])
            return code, out.getvalue(), err.getvalue()
        self.write("pkg/train.py", PLAIN)
        self.write("score.py", PLAIN_SCORER)
        self.write(".gitignore", "model.json\n")
        self.commit()
        self.assertEqual(cli("run")[0], 2)
        self.assertEqual(json.loads(cli("status", "--json")[1]), {"status": "not_configured"})
        code, out, _ = cli("setup", "--command", f"A=1 {sys.executable} -u -m pkg.train", "--checkpoint",
                           "model.json", "--scorer", str(self.repo / "score.py"))
        self.assertEqual(code, 0)
        self.assertIn("No PyTorch optimizer step was seen", out)
        self.assertEqual(cli("run")[0], 0)
        self.write("pkg/train.py", PLAIN.replace("range(50)", "range(5)"))
        code, out, _ = cli("run", "--json")
        self.assertEqual((code, json.loads(out)["status"]), (1, "fail"))
        self.assertEqual(json.loads(cli("status", "--json")[1])["last"]["codes"], ["score_regression"])
        history, = (self.work / "home/projects").glob("*/canary/history.jsonl")
        self.assertEqual([json.loads(line)["event"] for line in history.read_text().splitlines()],
                         ["setup", "run", "run"])


class RunnerTests(CanaryCase):
    def test_the_script_sees_its_normal_world_and_the_report_survives_every_exit(self):
        self.write("helper.py", "")
        script = ("import helper, json, random, sys\nrandom.seed(7)\n"
                  "print(json.dumps([random.random(), sys.argv[1:], __name__, sys.path[0], 'torch' in sys.modules]))\n")
        for ending, code in (("", 0), ("sys.exit(3)", 3), ("raise ValueError('x')", 1)):
            with self.subTest(ending):
                self.write("job.py", script + ending)
                plan = {"reads": str(self.work / "reads"), "report": str(self.work / "report.json"),
                        "names": [[str(self.repo), "."]], "protected": [], "seconds": 30}
                (self.work / "plan.json").write_text(json.dumps(plan))
                (self.work / "report.json").unlink(missing_ok=True)
                runs = [subprocess.run([sys.executable, *start, "job.py", "--a=1"], cwd=self.repo, capture_output=True)
                        for start in ([], [str(SCRIPTS / "canary_runner.py"), str(self.work / "plan.json")])]
                self.assertEqual([r.returncode for r in runs], [code, code])
                self.assertEqual(runs[0].stdout, runs[1].stdout)
                self.assertEqual(json.loads((self.work / "report.json").read_text())["steps"], 0)


if __name__ == "__main__":
    unittest.main()
