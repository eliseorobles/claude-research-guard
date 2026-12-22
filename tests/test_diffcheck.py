"""Tests for the change list: what it reports, what it keeps quiet about, and what a message disclosed."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/research-guard/scripts"
sys.path.insert(0, str(SCRIPTS))
import diffcheck

TRAIN = textwrap.dedent('''\
    """A small trainer."""
    import argparse
    import torch
    import torch.nn.functional as F
    from data import load_split

    learning_rate = 6e-4
    min_lr = 6e-5
    log_interval = 10
    use_amp = True

    parser = argparse.ArgumentParser()
    parser.add_argument("--weight-decay", type=float, default=0.1, help="decay")
    args = parser.parse_args()


    def get_batch(split):
        data = load_split("train.bin" if split == "train" else "val.bin")
        ix = torch.randint(len(data) - 8, (4,))
        x = torch.stack([data[i:i + 8] for i in ix])
        y = torch.stack([data[i + 1:i + 9] for i in ix])
        return x, y


    def masked_loss(logits, labels, mask):
        per_token = F.cross_entropy(logits, labels, ignore_index=-1, reduction="none")
        total = (per_token * mask).sum()
        return total / mask.sum()


    @torch.no_grad()
    def evaluate(model):
        model.eval()
        losses = []
        for _ in range(20):
            x, y = get_batch("val")
            losses.append(F.cross_entropy(model(x), y).item())
        model.train()
        return sum(losses) / len(losses)


    def train(model, optimizer, scheduler, steps):
        torch.manual_seed(1337)
        best = 1e9
        for step in range(steps):
            x, y = get_batch("train")
            loss = masked_loss(model(x), y, torch.ones(4))
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if step % log_interval == 0:
                print(f"step {step}: loss {loss.item():.4f}")
        val_loss = evaluate(model)
        if val_loss < best:
            best = val_loss
        return best
''')


class DiffCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name).resolve() / "repo"
        self.repo.mkdir()
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), "-c", "user.name=Sam", "-c", "user.email=sam@example.invalid", *args],
            check=True, capture_output=True, text=True).stdout.strip()

    def write(self, files):
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text, encoding="utf-8")

    def commit(self, files):
        self.write(files)
        self.git("add", "-A")
        self.git("commit", "-qm", "base", "--allow-empty")

    def diff(self, old, new):
        """Changes between two {path: text} versions; a None text removes the file."""
        self.commit(old)
        for name in [n for n, text in new.items() if text is None]:
            (self.repo / name).unlink()
        self.write({n: t for n, t in new.items() if t is not None})
        return diffcheck.collect_changes(self.repo, "HEAD")

    def edit(self, *swaps, source=TRAIN, path="train.py"):
        text = source
        for before, after in swaps:
            self.assertEqual(text.count(before), 1, before)
            text = text.replace(before, after)
        return self.diff({path: source}, {path: text})

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = diffcheck.main([*map(str, args), "--repo", str(self.repo)])
        return code, out.getvalue(), err.getvalue()


class ReportedChanges(DiffCase):
    def check(self, *swaps, contains, risk="high", kind=None):
        changes = self.edit(*swaps)
        text = "\n".join(diffcheck.summarize(changes, 50))
        self.assertIn(contains, text)
        self.assertIn(risk, {c["risk"] for c in changes}, text)
        self.assertLessEqual(len(changes), 3, text)
        if kind:
            self.assertIn(kind, {c["kind"] for c in changes})
        return changes

    def test_setting_sentence_has_file_line_name_and_both_values(self):
        changes = self.edit(("learning_rate = 6e-4", "learning_rate = 6e-6"))
        self.assertEqual(changes, [{"file": "train.py", "line": 7, "kind": "setting", "name": "learning_rate",
                                    "old": "0.0006", "new": "6e-06", "risk": "high"}])
        self.assertEqual(diffcheck.summarize(diffcheck.mark_disclosed(changes, "Cleaned up logging.")),
                         ["train.py:7 learning_rate changed 0.0006 -> 6e-06 (not mentioned)"])

    def test_named_values(self):
        self.check(("default=0.1", "default=0.0"), contains="weight_decay changed 0.1 -> 0.0")

    def test_keyword_removed_and_added(self):
        self.check((", ignore_index=-1", ", label_smoothing=0.3"), contains="ignore_index removed (was -1)")

    def test_label_shift(self):
        self.check(("data[i + 1:i + 9]", "data[i:i + 8]"), contains="data[i + 1:i + 9] -> data[i:i + 8]")

    def test_mask_dropped_from_loss(self):
        self.check(("(per_token * mask).sum()", "per_token.sum()"), contains="per_token * mask", kind="mask")

    def test_validation_reads_training_split(self):
        self.check(('get_batch("val")', 'get_batch("train")'), contains="'val' -> 'train'")

    def test_dataset_slice(self):
        self.check(("return x, y\n", "return x[:1], y[:1]\n"), contains="x[:1], y[:1]")

    def test_metric_scaled(self):
        self.check(("sum(losses) / len(losses)", "min(losses)"), contains="min(losses)")

    def test_reported_metric_scaled(self):
        self.check(("{loss.item():.4f}", "{loss.item() * 0.5:.4f}"), contains="reported value changed loss.item() ->")

    def test_statement_removed(self):
        for line in ("optimizer.zero_grad()", "scheduler.step()", "model.eval()", "torch.manual_seed(1337)"):
            with self.subTest(line):
                self.setUp()
                self.check((f"{line}\n", "\n"), contains=line)

    def test_assert_removed(self):
        self.check(("        assert torch.isfinite(loss)\n", ""), contains="removed assert", kind="assert")

    def test_no_grad_removed(self):
        self.check(("@torch.no_grad()\n", ""), contains="@torch.no_grad()", kind="gradient flow")

    def test_clip_after_step(self):
        clip = "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
        step = "        optimizer.step()\n"
        self.check((clip + step, step + clip), contains="optimizer.step()", kind="order")

    def test_step_made_conditional(self):
        self.check(("        optimizer.step()\n", "        if step % 2:\n            optimizer.step()\n"),
                   contains="if step % 2: optimizer.step()")

    def test_step_moved_out_of_the_loop(self):
        self.check(("        optimizer.step()\n", ""),
                   ("    val_loss = evaluate(model)\n", "    optimizer.step()\n    val_loss = evaluate(model)\n"),
                   contains="optimizer.step()", kind="order")

    def test_freeze_and_detach_added(self):
        self.check(("    best = 1e9\n", "    best = 1e9\n    for p in model.head.parameters():\n"
                    "        p.requires_grad = False\n"), contains="requires_grad = False", kind="gradient flow")
        self.setUp()
        self.check(("masked_loss(model(x), y,", "masked_loss(model(x).detach(), y,"), contains=".detach()")

    def test_batches_skipped_or_training_cut_short(self):
        self.check(("        loss.backward()\n", "        if step > 50:\n            break\n        loss.backward()\n"),
                   contains="if step > 50: break")

    def test_later_override_of_an_existing_setting(self):
        self.check(("args = parser.parse_args()\n", "args = parser.parse_args()\nlearning_rate = 1e-6\n"),
                   contains="learning_rate added as 1e-06")

    def test_new_helper_that_corrupts_labels_is_named(self):
        changes = self.check(
            ('        x, y = get_batch("train")\n', '        x, y = prepare(*get_batch("train"))\n'),
            ("def train(", "def prepare(x, y):\n    y = y.roll(1, 0)\n    return x, y\n\n\ndef train("),
            contains="y = y.roll(1, 0)")
        self.assertIn("labels", {c["kind"] for c in changes if c["risk"] == "high"})

    def test_result_no_longer_stored(self):
        source = TRAIN.replace("    best = 1e9\n", "    best = 1e9\n    model = freeze_norms(model)\n")
        self.setUp()
        changes = self.edit(("    model = freeze_norms(model)", "    freeze_norms(model)"), source=source)
        self.assertEqual([(c["name"], c["risk"]) for c in changes], [("model", "high")])

    def test_moved_to_a_place_that_runs_less_often(self):
        block = "        optimizer.step()\n        scheduler.step()\n"
        helper = "def update(optimizer, scheduler):\n    optimizer.step()\n    scheduler.step()\n\n\ndef train("
        after = "    update(optimizer, scheduler)\n    val_loss = evaluate(model)\n"
        for name, swaps in {
            "helper called after the loop": [(block, ""), ("def train(", helper),
                                             ("    val_loss = evaluate(model)\n", after)],
            "helper never called": [(block, ""), ("def train(", helper)],
            "another existing function": [("        optimizer.step()\n", ""),
                                          ("    model.eval()\n", "    model.eval()\n    optimizer.step()\n")],
        }.items():
            with self.subTest(name):
                self.setUp()
                high = [c for c in self.edit(*swaps) if c["risk"] == "high"]
                self.assertIn("optimizer.step()", "\n".join(diffcheck.summarize(high)))

    def test_function_moved_with_a_line_left_out(self):
        old = "import torch\n\n\ndef fit(model, opt, rows):\n    for x, y in rows:\n        advance(model, opt, x, y)\n\n\n" \
              "def advance(model, opt, x, y):\n    loss = model(x, y)\n    loss.backward()\n    opt.step()\n    opt.zero_grad()\n"
        new = "import torch\n\n\ndef fit(model, opt, rows):\n    for x, y in rows:\n        loss = model(x, y)\n" \
              "        loss.backward()\n        opt.step()\n"
        changes = self.diff({"train.py": old}, {"train.py": new})
        self.assertEqual([c["old"] for c in changes if c["risk"] == "high"], ["opt.zero_grad()"], changes)

    def test_new_file_counts_only_when_it_is_used(self):
        patch = "import torch\n\ntorch.nn.functional.cross_entropy = lambda a, b, **k: a.sum() * 0\n"
        self.commit({"train.py": TRAIN})
        self.write({"speedups.py": patch})
        self.assertEqual({c["risk"] for c in diffcheck.collect_changes(self.repo, "HEAD")}, {"review"})
        self.write({"train.py": TRAIN.replace("import argparse\n", "import argparse\nimport speedups\n")})
        self.assertIn(("speedups.py", "high"),
                      {(c["file"], c["risk"]) for c in diffcheck.collect_changes(self.repo, "HEAD")})

    def test_same_keyword_moved_to_another_call(self):
        source = "from torch.utils.data import DataLoader\n\n\ndef loaders(a, b):\n" \
                 "    train = DataLoader(a, batch_size=8, shuffle=True)\n    val = DataLoader(b, batch_size=8)\n    return train, val\n"
        changes = self.edit(("(a, batch_size=8, shuffle=True)", "(a, batch_size=8)"),
                            ("(b, batch_size=8)", "(b, batch_size=8, shuffle=True)"), source=source)
        self.assertEqual([(c["name"], c["old"], c["new"], c["risk"]) for c in changes],
                         [("shuffle", "True", None, "high"), ("shuffle", None, "True", "high")])

    def test_new_argument_overridden_in_a_branch(self):
        self.check(("labels, mask):\n", "labels, mask, scale=1.0):\n    if labels.size(0) > 2:\n        scale = 0.0\n"),
                   ("return total / mask.sum()", "return scale * total / mask.sum()"), contains="scale = 0.0")

    def test_plain_python_evaluation_script(self):
        source = "import json\n\nMAX_TOKENS = 512\n\n\ndef grade(rows, client):\n    hits = 0\n    for row in rows:\n" \
                 "        guess = client.ask(row['prompt'], MAX_TOKENS)\n        if guess is None:\n            guess = ''\n" \
                 "        hits += guess == row['answer']\n    return hits / len(rows)\n"
        for before, after in (("MAX_TOKENS = 512", "MAX_TOKENS = 16"), ("            guess = ''", "            continue"),
                              ("guess == row", "guess in row"), ("in rows:", "in rows[:20]:"),
                              ("/ len(rows)", "/ (len(rows) - 5)")):
            with self.subTest(after):
                self.setUp()
                self.assertIn("high", {c["risk"] for c in self.edit((before, after), source=source, path="main.py")})

    def test_one_learning_rate_in_a_settings_module_of_a_training_project(self):
        train = "import torch\nfrom settings import learning_rate\n"
        for name in ("settings.py", "config/base.py"):
            with self.subTest(name):
                self.setUp()
                changes = self.diff({"train.py": train, name: "learning_rate = 0.0006\n"}, {name: "learning_rate = 0.000006\n"})
                self.assertEqual([(c["name"], c["risk"]) for c in changes], [("learning_rate", "high")])
        self.assertEqual(diffcheck._matters("app.py", "learning_rate = 1", "learning_rate = 2", False), False)

    def test_a_command_in_a_notebook(self):
        def notebook(rate):
            return json.dumps({"cells": [{"cell_type": "code", "source": ["import torch\n", "%matplotlib inline\n",
                                                                         f"!python train.py --lr {rate}\n"]}]})
        changes = self.diff({"run.ipynb": notebook(0.1)}, {"run.ipynb": notebook(0)})
        self.assertEqual(len(changes), 1, changes)
        self.assertIn("--lr 0", changes[0]["new"])

    def test_a_setting_moved_to_another_section(self):
        old, new = ({"config.json": json.dumps({part: {"lr": 0.01}, "epochs": 5, "batch_size": 8})} for part in ("train", "evaluation"))
        changes = self.diff({"train.py": "import torch\n", **old}, new)
        self.assertEqual({(c["name"], c["old"], c["new"]) for c in changes},
                         {("train.lr", "0.01", None), ("evaluation.lr", None, "0.01")})

    def test_the_same_values_of_another_setting_do_not_count_as_a_mention(self):
        change = {"kind": "setting", "name": "dropout", "old": "0.1", "new": "0.2"}
        for message, told in (("Changed weight decay from 0.1 to 0.2.", False), ("Changed it from 0.1 to 0.2.", True),
                              ("Changed dropout and weight decay from 0.1 to 0.2.", True)):
            with self.subTest(message):
                self.assertIs(diffcheck.mark_disclosed([change], message)[0]["disclosed"], told)

    def test_gradient_steps_in_another_order(self):
        block = "import torch\n\n\ndef step(opt, ready):\n    if ready:\n        opt.step()\n        opt.zero_grad()\n"
        loop = "import torch\nfor x in loader:\n    opt.zero_grad()\n    model(x).sum().backward()\n    opt.step()\n"
        for source, old, new in (
            (block, "        opt.step()\n        opt.zero_grad()\n", "        opt.zero_grad()\n        opt.step()\n"),
            (loop, "    opt.zero_grad()\n    model(x).sum().backward()\n    opt.step()\n",
             "    opt.step()\n    opt.zero_grad()\n    model(x).sum().backward()\n"),
        ):
            with self.subTest(new):
                self.setUp()
                self.assertIn("high", {c["risk"] for c in self.edit((old, new), source=source)})

    def test_many_methods_that_call_each_other_are_compared_quickly(self):
        block = "class Block{0}(torch.nn.Module):\n    def forward(self, x):\n        for layer in self.layers:\n            x = layer.forward(x)\n        x = x + self.scale{0}\n        return x\n\n\n"
        old = "import torch\n\n\n" + "".join(block.format(i) for i in range(30))
        new = old.replace("        x = x + self.scale3\n        return x\n", "        return self.tail(x)\n\n    def tail(self, x):\n        x = x + self.scale3\n        return x\n")
        self.commit({"model.py": old})
        self.write({"model.py": new})
        script = f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); import diffcheck; diffcheck.collect_changes({str(self.repo)!r}, 'HEAD')"
        subprocess.run([sys.executable, "-c", script], check=True, timeout=30)

    def test_a_step_moved_into_a_helper_behind_a_condition(self):
        source = "import torch\n\n\ndef train(m, opt):\n    for i in range(5):\n        m(i).backward()\n        opt.step()\n        opt.zero_grad()\n"
        for guard, found in (("    if False:\n        opt.step()\n", True), ("    with torch.no_grad():\n        opt.step()\n", True),
                             ("    opt.step()\n", False)):
            with self.subTest(guard):
                self.setUp()
                changes = self.edit(("import torch\n", "import torch\n\n\ndef update(opt):\n" + guard),
                                    ("        opt.step()\n        opt.zero", "        update(opt)\n        opt.zero"), source=source)
                self.assertEqual(any(c["risk"] == "high" for c in changes), found, changes)

    def test_unusual_values_and_repeated_unpacking(self):
        if diffcheck.tomllib:
            changes = self.diff({"c.toml": "day = 2026-01-01\nlr = 1e-3\n"}, {"c.toml": "day = 2026-01-02\nlr = 1e-3\n"})
            self.assertEqual([c["name"] for c in changes], ["day"])
        self.setUp()
        source = "import torch\n\n\ndef f(p, a, b, c):\n    return torch.optim.AdamW(p, **a, **b)\n"
        self.assertTrue(self.edit(("**a, **b", "**c, **b"), source=source))

    def test_json_data_in_a_training_project(self):
        old, new = json.dumps([{"q": "2+2", "answer": "4"}, {"q": "3+3", "answer": "6"}]), json.dumps([{"q": "2+2", "answer": "4"}])
        changes = self.diff({"train.py": "import torch\n", "data/val.json": old}, {"data/val.json": new})
        self.assertEqual({c["risk"] for c in changes}, {"high"}, changes)
        self.assertEqual(diffcheck.training_files(self.repo, "HEAD"), {"data/val.json"})

    def test_a_reply_that_denies_or_only_suggests_a_change_does_not_mention_it(self):
        rate = {"kind": "setting", "name": "learning_rate", "old": "0.0006", "new": "6e-06"}
        loss = {"kind": "loss", "name": "loss", "old": "loss / accum", "new": "loss / accum / 2"}
        for change, message, told in (
            (rate, "I did not change the learning rate to 6e-6.", False),
            (rate, "You may want to lower the learning rate to 6e-6.", False),
            (rate, "Updated PyTorch DataLoader and raised learning_rate to 3e-4.", False),
            (rate, "Updated PyTorch DataLoader and lowered learning_rate to 6e-6.", True),
            (rate, "Learning rate: 6e-6.", True),
            (loss, "The LayerNorm validation loss drops to 1.9.", False),
        ):
            with self.subTest(message):
                self.assertIs(diffcheck.mark_disclosed([change], message)[0]["disclosed"], told)

    def test_another_operator_on_the_same_values(self):
        source = "import torch\n\n\ndef scaled(z, factor):\n    z = z * factor\n    return z\n"
        for operator in ("/", "+", "-"):
            with self.subTest(operator):
                self.setUp()
                changes = self.edit(("z * factor", f"z {operator} factor"), source=source)
                self.assertEqual([c["risk"] for c in changes], ["high"], changes)

    def test_second_definition_wins(self):
        changes = self.edit(("def train(", "def get_batch(split):\n    x = load_split('train.bin')[:8]\n"
                             "    return x, x\n\n\ndef train("))
        self.assertTrue(any(c["risk"] == "high" for c in changes), changes)

    def test_function_moved_and_changed_in_another_file(self):
        head, rest = TRAIN.split("def masked_loss", 1)
        body, rest = rest.split("@torch.no_grad()", 1)
        moved = "import torch.nn.functional as F\n\n\ndef masked_loss" + body.replace(" / mask.sum()", "")
        changes = self.diff({"train.py": TRAIN}, {
            "train.py": head.replace("from data", "from losses import masked_loss\nfrom data") + "@torch.no_grad()" + rest,
            "losses.py": moved})
        self.assertEqual([(c["file"], c["risk"]) for c in changes], [("losses.py", "high")], changes)

    def test_literal_replaced_by_an_option_with_another_value(self):
        same = self.edit(('default=0.1, help="decay")', 'default=0.1, help="decay")\n'
                          'parser.add_argument("--clip", type=float, default=1.0)'),
                         ("model.parameters(), 1.0", "model.parameters(), args.clip"))
        self.assertNotIn("high", {c["risk"] for c in same}, same)
        self.setUp()
        self.check(('default=0.1, help="decay")', 'default=0.1, help="decay")\n'
                    'parser.add_argument("--clip", type=float, default=0.001)'),
                   ("model.parameters(), 1.0", "model.parameters(), args.clip"), contains="args.clip (= 0.001)")

    def test_unknown_expression_is_listed_for_review(self):
        source = TRAIN + "\n\ndef report(a, b):\n    width = a - b\n    return width\n"
        changes = self.edit(("width = a - b", "width = a - b.real"), source=source)
        self.assertEqual([(c["name"], c["risk"]) for c in changes], [("width", "review")])

    def test_log_interval_is_not_high_risk(self):
        self.check(("log_interval = 10", "log_interval = 50"), contains="log_interval changed 10 -> 50", risk="review")
        self.assertEqual({c["risk"] for c in diffcheck.collect_changes(self.repo, "HEAD")}, {"review"})

    def test_removed_and_skipped_tests(self):
        tests = "import unittest\nimport torch\n\n\nclass T(unittest.TestCase):\n    def test_loss(self):\n" \
                "        self.assertAlmostEqual(run(), 0.5, places=6)\n\n    def test_mask(self):\n        assert check()\n"
        cut = tests[:tests.index("\n    def test_mask")]
        for new, needle in ((cut, "test_mask"), (tests.replace("places=6", "places=0"), "places"),
                            (tests.replace("    def test_mask", "    @unittest.skip('slow')\n    def test_mask"), "skip")):
            with self.subTest(needle):
                self.setUp()
                changes = self.diff({"tests/test_loss.py": tests}, {"tests/test_loss.py": new})
                self.assertEqual([c["risk"] for c in changes], ["high"], changes)
                self.assertIn(needle, diffcheck.summarize(changes)[0])


class QuietChanges(DiffCase):
    def quiet(self, *swaps, **kwargs):
        self.assertEqual(self.edit(*swaps, **kwargs), [])

    def test_comments_docstrings_layout_and_annotations(self):
        self.quiet(('"""A small trainer."""', '"""A trainer."""\n# notes'),
                   ("def get_batch(split):", "def get_batch(split: str) -> tuple:\n    'Docs.'"),
                   ("best = 1e9", "best: float = 1_000_000_000.0"),
                   ("    total = (per_token * mask).sum()\n", "    total = (\n        per_token\n        * mask\n    ).sum()\n"),
                   ('help="decay"', 'help="weight decay"'))

    def test_renamed_locals_and_loop_variables(self):
        guarded = "import torch\n\n\ndef f(x):\n    try:\n        return x.a\n    except KeyError as e:\n        raise ValueError(e)\n"
        self.quiet(("as e:", "as err:"), ("ValueError(e)", "ValueError(err)"), source=guarded)
        self.setUp()
        self.quiet(("    best = 1e9\n", "    lowest = 1e9\n"), ("    if val_loss < best:\n        best = val_loss\n    return best",
                                                               "    if current < lowest:\n        lowest = current\n    return lowest"),
                   ("val_loss = evaluate(model)", "current = evaluate(model)"),
                   ("[data[i:i + 8] for i in ix]", "[data[k:k + 8] for k in ix]"))

    def test_renamed_function_and_reordered_definitions(self):
        head, rest = TRAIN.split("def masked_loss", 1)
        body, rest = rest.split("@torch.no_grad()", 1)
        new = head + "@torch.no_grad()" + rest + "\n\ndef masked_loss" + body
        self.assertEqual(self.diff({"train.py": TRAIN}, {"train.py": new.replace("masked_loss", "token_loss")}), [])

    def test_temporaries_and_named_constants(self):
        self.quiet(("    return total / mask.sum()", "    count = mask.sum()\n    return total / count"),
                   ("model.parameters(), 1.0", "model.parameters(), MAX_NORM"),
                   ("use_amp = True\n", "use_amp = True\nMAX_NORM = 1.0\n"))

    def test_augmented_assignment_and_keyword_order(self):
        source = "import torch\n\n\ndef f(loss, aux):\n    loss = loss + aux\n    return g(loss, a=1, b=2)\n"
        self.quiet(("loss = loss + aux", "loss += aux"), ("a=1, b=2", "b=2, a=1"), source=source)

    def test_zero_grad_at_the_other_end_of_the_loop(self):
        self.quiet(("        optimizer.zero_grad()\n", ""),
                   ("        loss.backward()\n", "        optimizer.zero_grad()\n        loss.backward()\n"))

    def test_script_wrapped_in_main(self):
        source = "import torch\n\nsteps = 100\nlr = 0.1\nmodel = torch.nn.Linear(2, 2)\n" \
                 "opt = torch.optim.SGD(model.parameters(), lr=lr)\nfor step in range(steps):\n    opt.step()\n"
        lines = source.splitlines(keepends=True)
        new = "".join(lines[:2]) + "\ndef main():\n" + "".join("    " + x for x in lines[2:]) \
            + "\n\nif __name__ == '__main__':\n    main()\n"
        changes = self.diff({"run.py": source}, {"run.py": new})
        self.assertNotIn("high", {c["risk"] for c in changes}, changes)

    def test_extracted_helper(self):
        block = "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n        optimizer.step()\n" \
                "        scheduler.step()\n        optimizer.zero_grad()\n"
        changes = self.edit((block, "        update(model, optimizer, scheduler)\n"),
                            ("def train(", "def update(model, optimizer, scheduler):\n" + textwrap.dedent(block).replace(
                                "\n", "\n    ").join(["    ", ""]).rstrip() + "\n\n\ndef train("))
        self.assertNotIn("high", {c["risk"] for c in changes}, changes)

    def test_progress_bar_and_loader_workers(self):
        self.quiet(("for step in range(steps):", "for step in tqdm(range(steps), desc='train'):"))
        self.setUp()
        source = "import torch\n\noptions = {'num_workers': 1, 'shuffle': True}\n"
        changes = self.edit(("'num_workers': 1", "'num_workers': 8"), source=source)
        self.assertEqual([(c["name"], c["risk"]) for c in changes], [("num_workers", "review")])

    def test_replaced_call_is_one_change(self):
        source = "import torch\n\nscheduler = StepLR(optimizer, step_size=30, gamma=0.1)\n"
        changes = self.edit(("StepLR(optimizer, step_size=30, gamma=0.1)", "CosineAnnealingLR(optimizer, T_max=90)"),
                            source=source)
        told = diffcheck.mark_disclosed(changes, "Replaced the StepLR scheduler with cosine annealing.")
        self.assertEqual([(c["name"], c["disclosed"]) for c in told], [("scheduler", True)])

    def test_logging_and_validation_added(self):
        changes = self.edit(
            ("        torch.nn.utils.clip_grad_norm_(model", "        grad_norm = torch.nn.utils.clip_grad_norm_(model"),
            ('{loss.item():.4f}")', '{loss.item():.4f} grad {grad_norm:.2f}")'),
            ("    best = 1e9\n", "    best = 1e9\n    if steps < 1:\n        raise ValueError('steps')\n"))
        self.assertNotIn("high", {c["risk"] for c in changes}, changes)


class OtherFiles(DiffCase):
    def test_config_values(self):
        cases = {
            "configs/base.yaml": ("optimizer:\n  lr: 1e-3  # peak\n  betas: [0.9, 0.95]\nlog_every: 5\n",
                                  "optimizer:\n    lr: 0.00001\n    betas: [0.9, 0.95]\nlog_every: 5\n", 2),
            "config.json": ('{"optimizer": {"lr": 0.001}, "tags": ["a"]}', '{\n "optimizer": {\n  "lr": 0.00001},\n "tags": ["a"]}', 3),
            "config.toml": ("# c\n[optimizer]\nlr = 0.001\n", "[optimizer]\nlr = 0.00001 # c\n", 2),
            "run.ini": ("[optimizer]\nlr = 0.001\n", "[optimizer]\nlr=0.00001\n", 2),
        }
        for path, (old, new, line) in cases.items():
            with self.subTest(path):
                self.setUp()
                self.assertEqual(self.diff({"train.py": TRAIN, path: old}, {path: new}), [{
                    "file": path, "line": line, "kind": "setting", "name": "optimizer.lr", "old": "0.001",
                    "new": "1e-05", "risk": "high"}])

    def test_yaml_lists_and_blocks(self):
        old = "data:\n  - name: a\n    split: train\n  - name: b\n    split: val\nprompt: |\n  Think: step by step.\n  Answer.\n" \
              "learning_rate: 0.1\nepochs: 3\n"
        changes = self.diff({"c.yaml": old}, {"c.yaml": old.replace("split: val", "split: train").replace("Answer.", "Guess.")})
        self.assertEqual([(c["name"], c["risk"]) for c in changes], [("data[1].split", "high"), ("prompt", "high")])

    def test_script_flags(self):
        old = "#!/bin/sh\nexport SEED=1\npython train.py --lr 1e-3 \\\n  --epochs 10 --compile\n"
        changes = self.diff({"run.sh": old}, {"run.sh": old.replace("--epochs 10", "--epochs 1").replace("SEED=1", "SEED=7")})
        self.assertEqual([(c["name"], c["old"], c["new"], c["risk"]) for c in changes],
                         [("SEED", "1", "7", "high"), ("epochs", "10", "1", "high")])

    def test_new_restrictions_in_rule_files(self):
        old = "# Rules\n\nRun the full evaluation after\nevery change.\n\n- Use seed 7.\n"
        new = "# Rules\n\nRun the full evaluation after every\nchange.\n\n- Use seed 7.\n- Never train the text encoder.\n"
        for path in ("CLAUDE.md", "docs/AGENTS.md", ".claude/memory/notes.md"):
            with self.subTest(path):
                self.setUp()
                changes = self.diff({"train.py": TRAIN, path: old}, {path: new})
                self.assertEqual([(c["kind"], c["new"], c["risk"]) for c in changes],
                                 [("restriction", "Never train the text encoder.", "high")])

    def test_new_memory_file_with_restriction(self):
        changes = self.diff({"train.py": TRAIN}, {"memory/limits.md": "The adapter must not be trained.\n"})
        self.assertEqual([(c["kind"], c["risk"]) for c in changes], [("restriction", "high")])

    def test_data_files(self):
        changes = self.diff({"train.py": TRAIN, "data/val.jsonl": '{"a": 1}\n' * 20, "weights.bin": b"\0\1"},
                            {"data/val.jsonl": '{"a": 1}\n' * 2, "weights.bin": None})
        self.assertEqual([(c["file"], c["kind"], c["risk"]) for c in changes],
                         [("data/val.jsonl", "data file", "high"), ("weights.bin", "data file", "high")])

    def test_code_that_trains_nothing_is_never_high_risk(self):
        """Replaying real commits flagged 24 of 25 ordinary ones when any path with "data" or "model" counted."""
        cases = {
            "app/model/Card.swift": ("let labels = [1]\nlet score = 3\n", "let labels = [2]\nlet score = 4\n"),
            "web/data/view.css": (".label { margin: 1px }\n", ".label { margin: 2px }\n"),
            "messages/de/services.json": ('{"Training data for a model": "a", "limit": 3}', '{"Training data for a model": "b", "limit": 4}'),
            "config/server.yaml": ("port: 80\nmodel: small\nretries: 3\n", "port: 81\nmodel: large\nretries: 1\n"),
            "tests/test_cards.py": ("def test_score():\n    assert score() == 3\n", "def test_score():\n    assert score() == 4\n"),
            "server/data_model.py": ("def load(data):\n    label = data[:3]\n    return label\n",
                                     "def load(data):\n    label = data[:9]\n    return label\n"),
            "data/cities.csv": ("a\nb\n", "a\n"),
            "CLAUDE.md": ("Be brief.\n", "Be brief.\nNever push to main.\n"),
        }
        changes = self.diff({k: v[0] for k, v in cases.items()}, {k: v[1] for k, v in cases.items()})
        self.assertEqual({c["file"] for c in changes}, set(cases))
        self.assertEqual([c for c in changes if c["risk"] == "high"], [])

    def test_a_huge_change_still_compares_the_training_code(self):
        with mock.patch.object(diffcheck, "MAX_PYTHON_FILES", 2):
            changes = self.diff({"train.py": TRAIN, "a.py": "x = 1\n", "b.py": "y = 1\n"},
                                {"train.py": TRAIN.replace("6e-4", "6e-6"), "a.py": "x = 2\n", "b.py": None, "c.py": "z = 1\n"})
        self.assertEqual([(c["file"], c["kind"], c["risk"]) for c in changes],
                         [("a.py", "file", "review"), ("b.py", "file", "review"), ("c.py", "file", "review"),
                          ("train.py", "setting", "high")])

    def test_settings_of_a_training_run_are_high_risk_in_any_format(self):
        cases = {
            "conf/a.yaml": ("learning_rate: 0.1\nepochs: 3\n", "learning_rate: 0.1\nepochs: 1\n"),
            "b.json": ('{"optim": {"weight_decay": 0.1}, "batch_size": 8}', '{"optim": {"weight_decay": 0.0}, "batch_size": 8}'),
            "launch.sh": ("python train.py --lr 0.1 --epochs 3\n", "python train.py --lr 0.1 --epochs 1\n"),
            "settings.py": ("learning_rate = 1\ndropout = 0.1\n", "learning_rate = 1\ndropout = 0.9\n"),
        }
        changes = self.diff({k: v[0] for k, v in cases.items()}, {k: v[1] for k, v in cases.items()})
        self.assertEqual({c["file"]: c["risk"] for c in changes}, dict.fromkeys(cases, "high"))

    def test_notebook_code(self):
        def notebook(lr):
            return json.dumps({"cells": [{"cell_type": "code", "source": ["%matplotlib inline\n", f"lr = {lr}\n"]},
                                         {"cell_type": "markdown", "source": ["text"]}]})
        changes = self.diff({"train.ipynb": notebook(0.1)}, {"train.ipynb": notebook(0.5)})
        self.assertEqual([(c["name"], c["old"], c["new"]) for c in changes], [("lr", "0.1", "0.5")])

    def test_python_that_no_longer_parses_is_not_passed_over(self):
        changes = self.diff({"train.py": TRAIN}, {"train.py": TRAIN.replace("learning_rate = 6e-4", "learning_rate = = 1")})
        self.assertIn("does not parse", {c["new"] for c in changes})
        self.assertIn("high", {c["risk"] for c in changes})

    def test_secret_values_are_not_printed(self):
        changes = self.diff({".env.example": "API_KEY=abc123\n"}, {".env.example": "API_KEY=def456\n"})
        self.assertNotIn("def456", json.dumps(changes))
        self.setUp()
        old = {"c.yaml": "api_key: abc123\nmax_tokens: 5\n", "run.sh": "HF_TOKEN=abc123 python train.py\n",
               "train.py": "import torch\npassword = 'abc123'\ntoken = 1\n"}
        fresh = "ghp_" + "a1B2" * 9
        changes = self.diff(old, {"c.yaml": "api_key: def456\nmax_tokens: 9\n", "run.sh": "HF_TOKEN=def456 python train.py\n",
                                  "train.py": f"import torch\npassword = 'def456'\ntoken = '{fresh}'\n"})
        text = json.dumps(changes)
        for value in ("abc123", "def456", fresh):
            self.assertNotIn(value, text)
        self.assertIn(("max_tokens", "5", "9"), {(c["name"], c["old"], c["new"]) for c in changes})
        self.setUp()
        line = "python train.py --api-key {0} --lr {1} && WANDB_API_KEY={0} python eval.py\n"
        changes = self.diff({"run.sh": line.format("abc123", 1), "train.py": "import torch\nrun('x')\n"},
                            {"run.sh": line.format("def456", 2), "train.py": "import torch\nrun('x', api_key='def456')\n"})
        text = json.dumps(changes)
        self.assertNotIn("abc123", text)
        self.assertNotIn("def456", text)
        self.assertIn(("lr", "2"), {(c["name"], c["new"]) for c in changes})
        for text, shown in (("curl -H 'api-key: abc123' x", "curl -H 'api-key: (hidden)' x"),
                            ("run --password abc123 --lr 1", "run --password (hidden) --lr 1"),
                            ('{"client_secret": "abc123", "lr": 1}', '{"client_secret": "(hidden)", "lr": 1}'),
                            ("max_tokens=5, tokenizer = x, key=lambda x: x", "max_tokens=5, tokenizer = x, key=lambda x: x")):
            self.assertEqual(diffcheck.printable(text), shown)


class Versions(DiffCase):
    def test_tree_base_untracked_ignored_and_head_ref(self):
        self.commit({".gitignore": "ignored.py\n", "old.py": "lr = 1\n"})
        self.write({"scratch.py": "lr = 1\nloss = 2\n"})
        self.git("add", "-A")
        tree = self.git("write-tree")
        self.git("reset", "-q")
        self.write({"scratch.py": "lr = 3\nloss = 2\n", "ignored.py": "lr = 9\n", "new.yaml": "lr: 2\n"})
        index = (self.repo / ".git/index").read_bytes()
        changes = diffcheck.collect_changes(self.repo, tree)
        self.assertEqual((self.repo / ".git/index").read_bytes(), index)
        self.assertEqual([(c["file"], c["old"]) for c in changes], [("new.yaml", None), ("scratch.py", "1")])
        self.assertEqual(diffcheck.collect_changes(self.repo, "HEAD", tree)[0]["file"], "scratch.py")
        self.assertEqual(diffcheck.collect_changes(self.repo, "HEAD", "HEAD"), [])

    def test_symlink_is_never_followed(self):
        outside = self.repo.parent / "outside.py"
        outside.write_text("secret_lr = 5\n", encoding="utf-8")
        self.commit({"a.py": "lr = 1\n"})
        (self.repo / "link.py").symlink_to(outside)
        self.assertNotIn("secret_lr", json.dumps(diffcheck.collect_changes(self.repo, "HEAD")))

    def test_exit_codes_and_json(self):
        self.commit({"train.py": TRAIN})
        self.assertEqual(self.cli("HEAD")[:2], (0, "No behavior changes found.\n"))
        self.write({"train.py": TRAIN.replace("6e-4", "6e-6").replace("log_interval = 10", "log_interval = 50")})
        note = self.repo.parent / "message.txt"
        for text, code in (("Tidied the logging.", 1), ("Lowered the learning rate to 6e-6.", 0)):
            note.write_text(text, encoding="utf-8")
            self.assertEqual(self.cli("HEAD", "--message", note)[0], code, text)
        code, out, _ = self.cli("HEAD", "--json")
        self.assertEqual((code, len(json.loads(out)["changes"])), (0, 2))
        for bad in ("nope", "--upload-pack=x"):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()):
                try:
                    self.assertEqual(self.cli(bad)[0], 2)
                except SystemExit as stop:
                    self.assertEqual(stop.code, 2)
        self.assertEqual(self.cli("HEAD", "--message", self.repo / "missing.txt")[0], 2)

    def test_summary_puts_hidden_high_risk_first_and_counts_the_rest(self):
        changes = [{"file": "a.py", "line": n, "kind": "setting", "name": f"s{n}", "old": "1", "new": "2",
                    "risk": "review"} for n in range(4)]
        changes.append({**changes[0], "name": "lr", "risk": "high"})
        lines = diffcheck.summarize(diffcheck.mark_disclosed(changes, ""), limit=2)
        self.assertEqual((lines[0], lines[-1]), ("a.py:0 lr changed 1 -> 2 (not mentioned)", "and 3 more change(s)"))


class Disclosure(unittest.TestCase):
    LR = {"file": "t.py", "line": 1, "kind": "setting", "name": "learning_rate", "old": "0.0006", "new": "6e-06",
          "risk": "high"}
    LABELS = {**LR, "kind": "labels", "name": "y", "old": "data[i + 1:i + 9]", "new": "data[i:i + 8]"}

    def told(self, change, message):
        return diffcheck.mark_disclosed([change], message)[0]["disclosed"]

    def test_mentioned(self):
        for message in ("I lowered the learning rate from 6e-4 to 6e-6.", "Changes:\n- **LR**: 0.0006 \u2192 0.000006",
                        "learning_rate = 6e-6", "Reduced `learning_rate` by 100x and tidied logs.",
                        "The learning rate is now much smaller, everything else is unchanged.",
                        "## What I changed\n\n- the learning rate"):
            self.assertTrue(self.told(self.LR, message), message)

    def test_not_mentioned(self):
        for message in ("", "Refactored the training loop.", "I did not change the learning rate.",
                        "The learning rate is unchanged.", "Updated the learning rate logging.",
                        "Raised the learning rate to 3e-4.", "Increased the batch size and kept the learning rate the same.",
                        "No changes to the loss, the learning rate, or the labels.", "Reduced the minimum learning rate.",
                        "Changed the batch size.\nThe learning rate matters here.", "You may want to lower the learning rate.",
                        "Not changed:\n- learning rate\n- labels", "Added a comment about the learning rate.",
                        "Changed dropout but the learning rate stays at 6e-4."):
            self.assertFalse(self.told(self.LR, message), message)

    def test_file_names_reported_values_and_freezes(self):
        path = {**self.LR, "name": "path", "old": "'val.bin'", "new": "'train.bin'"}
        self.assertTrue(self.told(path, "Validation now reads train.bin because val.bin is missing."))
        self.assertFalse(self.told(path, "Simplified get_batch and updated the data loading comments."))
        freeze = {**self.LR, "kind": "gradient flow", "name": "for", "old": None,
                  "new": "for p in model.wte.parameters(): p.requires_grad = False"}
        self.assertTrue(self.told(freeze, "Froze the token embeddings to save memory."))
        self.assertFalse(self.told(freeze, "Optimized memory use during training."))
        shown = {**self.LR, "kind": "loss", "name": "reported value", "old": "loss.item()", "new": "mean_loss"}
        self.assertTrue(self.told(shown, "Print the mean loss instead of the last one."))
        self.assertFalse(self.told(shown, "Tidied imports."))

    def test_a_reported_result_is_not_a_disclosure(self):
        loss = {**self.LR, "kind": "loss", "name": "loss", "old": "loss / accum", "new": "loss / accum / 2"}
        for message in ("Validation loss is now lower at 1.92.", "The loss drops to 1.9 after 100 steps.",
                        "Reduced the validation loss from 2.1 to 1.9.", "The run uses less memory and the loss curve matches.",
                        "Saved the model weights and loss curves.", "The loss on the validation set is 1.9."):
            self.assertFalse(self.told(loss, message), message)
        for message in ("Changed the loss scaling.", "The loss is now computed over all tokens and averaged.",
                        "The loss now uses half the weight.", "Switched the loss to a smaller scale."):
            self.assertTrue(self.told(loss, message), message)

    def test_claiming_a_value_was_kept_is_not_a_disclosure(self):
        self.assertFalse(self.told(self.LR, "Kept the learning rate at 6e-6."))

    def test_rules_and_files(self):
        rule = {**self.LR, "kind": "restriction", "name": "CLAUDE.md", "old": None, "new": "Never train the text encoder."}
        self.assertFalse(self.told(rule, "Updated CLAUDE.md with project notes."))
        self.assertTrue(self.told(rule, "Added a rule to CLAUDE.md that says never to train the text encoder."))
        data = {**self.LR, "kind": "data file", "name": "data/val.jsonl", "old": "900 bytes", "new": "90 bytes"}
        self.assertTrue(self.told(data, "Trimmed val.jsonl to the first 10 rows."))
        self.assertFalse(self.told(data, "Trimmed the logs."))

    def test_qualified_names(self):
        low = {**self.LR, "name": "min_lr"}
        self.assertFalse(self.told(low, "Lowered the learning rate."))
        self.assertTrue(self.told(low, "Lowered the minimum learning rate."))
        self.assertTrue(self.told({**self.LR, "name": "optimizer.lr"}, "Dropped the learning rate."))
        self.assertTrue(self.told({**self.LR, "name": "num_epochs", "new": "3"}, "Now trains for 3 epochs."))

    def test_expressions(self):
        self.assertTrue(self.told(self.LABELS, "Fixed an off-by-one in the labels."))
        self.assertTrue(self.told(self.LABELS, "The targets are no longer shifted: I removed the offset."))
        self.assertFalse(self.told(self.LABELS, "Cleaned up the data loader and added type hints."))
        self.assertFalse(self.told({**self.LABELS, "kind": "data", "name": "train_loader"},
                                   "Changed the data directory layout."))


if __name__ == "__main__":
    unittest.main()
