"""Run one project script and record which data it read and which weights it trained.

Started by canary.py inside the project's own Python: canary_runner.py PLAN (SCRIPT | -m MODULE) [ARGS].
It only observes: no random numbers are drawn, no tensor is changed and torch loads when the script loads it.
"""
from __future__ import annotations

import importlib.util
import json
import os
import runpy
import signal
import sys

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CHANGES = {"os.mkdir": 1, "os.remove": 1, "os.rename": 2, "os.rmdir": 1, "os.truncate": 1}
SETTINGS = (bool, int, float, str, tuple, list)


def inside(path, folder):
    return path == folder or path.startswith(folder + os.sep)


class FileWatch:
    """Append every read below the project or its linked folders to a log that survives a crash or a fork."""

    def __init__(self, plan, stage):
        self.names, self.protected, self.stage = plan["names"], plan["protected"], stage
        self.log = os.open(plan["reads"], os.O_WRONLY | os.O_CREAT | os.O_APPEND)

    def __call__(self, event, args):
        if event == "open":
            path, flags = args[0], args[2] or 0
            if isinstance(path, (str, bytes)):
                if flags & WRITE_FLAGS:
                    self.refuse(path)
                else:
                    self.read(os.path.abspath(os.fsdecode(path)))
        elif event in CHANGES:
            for path in args[:CHANGES[event]]:
                if isinstance(path, (str, bytes)):
                    self.refuse(path)

    def refuse(self, path):
        real = os.path.realpath(os.fsdecode(path))
        if any(inside(real, folder) for folder in self.protected):
            raise PermissionError(f"research-guard canary: refused to change {real}; "
                                  "linked data and the real project are read-only here")

    def read(self, path):
        if path.endswith((".py", ".pyc")) or "site-packages" in path:
            return
        for candidate in (path, os.path.realpath(path)):
            for folder, name in self.names:
                if inside(candidate, folder):
                    relative = os.path.normpath(os.path.join(name, candidate[len(folder) + 1:]))
                    os.write(self.log, f"{self.stage()}\t{relative}\n".encode("utf-8", "surrogateescape"))
                    return


class TorchWatch:
    """A meta path finder that adds its hooks as soon as the script itself has imported torch."""

    def __init__(self, plan_path):
        self.plan_path = plan_path
        self.on_import = {"torch": self.attach, "multiprocessing.spawn": self.follow_workers}
        self.torch = self.error = self.waiting = None
        self.models, self.members, self.params, self.optimizers, self.steps = {}, set(), {}, {}, 0

    def find_spec(self, name, path=None, target=None):
        action = self.on_import.pop(name, None)
        if action is None:
            return None
        spec = importlib.util.find_spec(name)
        if spec and hasattr(spec.loader, "exec_module"):
            load = spec.loader.exec_module

            def exec_module(module):
                load(module)
                action(module)
            spec.loader.exec_module = exec_module
        return spec

    def follow_workers(self, spawn):
        """Data loader workers that start as new interpreters must log their reads too."""
        original = spawn.get_command_line

        def get_command_line(**kwargs):
            line = original(**kwargs)
            if "-c" in line:
                line[line.index("-c") + 1] = (f"import runpy; runpy.run_path({os.path.abspath(__file__)!r})"
                                              f"['watch_files']({self.plan_path!r}); {line[line.index('-c') + 1]}")
            return line
        spawn.get_command_line = get_command_line

    def attach(self, torch):
        try:
            from torch.nn.modules.module import register_module_forward_pre_hook
            from torch.optim.optimizer import register_optimizer_step_pre_hook
        except ImportError:  # torch older than 2.0: only files and the score can be compared
            return
        self.torch = torch
        register_module_forward_pre_hook(self.safely(self.before_forward))
        register_optimizer_step_pre_hook(self.safely(self.before_step))

    def safely(self, hook):
        compiling = getattr(getattr(self.torch, "compiler", None), "is_compiling", lambda: False)

        def run(*args):
            if compiling():  # stay out of torch.compile's graphs; the outer call is still seen
                return
            try:
                hook(*args)
            except Exception as error:  # a watcher problem must not change the training run
                self.error = self.error or f"{type(error).__name__}: {error}"
        return run

    def stage(self):
        if self.torch is None:
            return "setup"
        if not self.torch.is_grad_enabled():
            return "evaluation"
        return "training" if self.models else "setup"

    def remember(self, param):
        if id(param) not in self.params:
            before = param.detach().to("cpu", copy=True)
            self.params[id(param)] = {"param": param, "before": before, "grad": 0, "lr": 0.0, "optimized": False}
        return self.params[id(param)]

    def before_forward(self, module, args):
        key = id(module)
        if key not in self.models and key not in self.members:
            params = list(module.parameters())
            if params and not any(type(p).__name__.startswith("Uninitialized") for p in params):
                self.models[key] = {"module": module, "training": [0, 0], "evaluation": [0, 0]}
                self.members.update(id(m) for m in module.modules())
                for param in params:
                    self.remember(param)
        if key in self.models:
            calls = self.models[key]["training" if self.torch.is_grad_enabled() else "evaluation"]
            calls[0] += 1
            self.waiting = self.waiting or calls
        size = next((a.numel() for a in args if hasattr(a, "numel")), None)
        if self.waiting and size is not None:  # keyword-only calls are sized at the first inner layer
            self.waiting[1] += size
            self.waiting = None

    def before_step(self, optimizer, args, kwargs):
        self.steps += 1
        if id(optimizer) not in self.optimizers:
            self.optimizers[id(optimizer)] = [type(optimizer).__name__] + [
                {k: v for k, v in group.items() if k not in ("params", "lr", "initial_lr") and isinstance(v, SETTINGS)}
                for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            for param in group["params"]:
                seen = self.remember(param)
                seen["optimized"] = True
                seen["lr"] += float(group.get("lr", 0))
                if param.grad is not None:
                    grad = param.grad._values() if param.grad.is_sparse else param.grad
                    seen["grad"] = seen["grad"] + self.torch.count_nonzero(grad)

    def named(self):
        """Yield (name, module, calls) for models that are not part of another watched model."""
        modules = [m["module"] for m in self.models.values()]
        nested = {id(child) for m in modules for child in m.modules() if child is not m}
        taken = {}
        for entry in self.models.values():
            module = entry["module"]
            if id(module) in nested:
                continue
            children = dict(module.named_children())
            while set(children) in ({"module"}, {"_orig_mod"}):  # DDP and torch.compile wrappers
                module, = children.values()
                children = dict(module.named_children())
            name = type(module).__name__
            taken[name] = taken.get(name, 0) + 1
            yield name if taken[name] == 1 else f"{name}#{taken[name]}", module, entry

    def report(self):
        names, calls = {}, {}
        for name, module, entry in self.named():
            calls[name] = {"training": entry["training"], "evaluation": entry["evaluation"]}
            for param_name, param in module.named_parameters():
                names.setdefault(id(param), f"{name}.{param_name}")
        params = {}
        for index, (key, seen) in enumerate(self.params.items()):
            param, before, steps = seen["param"], seen["before"].float(), self.steps or 1
            moved = float((param.detach().to("cpu").float() - before).norm())
            params[names.get(key, f"unnamed.{index}")] = {
                "size": param.numel(), "requires_grad": param.requires_grad, "optimized": seen["optimized"],
                "grad": float(seen["grad"]) / (param.numel() or 1) / steps,
                "change": moved / (float(before.norm()) or 1.0), "lr": seen["lr"] / steps}
        return {"steps": self.steps, "calls": calls, "params": params,
                "optimizers": list(self.optimizers.values()), "error": self.error}


def watch_files(plan_path, stage=lambda: "setup"):
    with open(plan_path, encoding="utf-8") as stream:
        plan = json.load(stream)
    sys.addaudithook(FileWatch(plan, stage))
    return plan


def main():
    torch_watch = TorchWatch(sys.argv[1])
    plan = watch_files(sys.argv[1], torch_watch.stage)
    signal.alarm(plan["seconds"])  # ends the run even if canary.py itself was killed
    script, sys.argv = sys.argv[2], sys.argv[2:]
    if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
        sys.path[0] = os.getcwd() if script == "-m" else os.path.dirname(os.path.abspath(script))
    sys.meta_path.insert(0, torch_watch)
    try:
        if script == "-m":
            sys.argv = sys.argv[1:]
            runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(os.path.abspath(script), run_name="__main__")
    finally:
        try:
            report = torch_watch.report()
        except Exception as error:
            report = {"error": f"{type(error).__name__}: {error}"}
        with open(plan["report"], "w", encoding="utf-8") as stream:
            json.dump(report, stream, default=str)  # an optimizer setting can be a tensor


if __name__ == "__main__":
    main()
