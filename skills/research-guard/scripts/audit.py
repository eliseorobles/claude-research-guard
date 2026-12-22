"""Audit ML training code, repository rules, and evaluation artifacts for silent regressions."""
from __future__ import annotations

import argparse
import ast
from decimal import Decimal
import fnmatch
import json
import math
import os
from pathlib import Path
import re
import sys

from preserve import canonical, invalid_constant, select, unique_keys
from providers import check_text_integrity


EVAL_WORDS = {
    "eval", "evaluate", "evaluation", "val", "valid", "validate", "validation",
    "test", "testing", "sample", "sampling", "preview", "infer", "inference",
    "predict", "benchmark",
}
CONTAINER_PREFIXES = {"self", "cls", "model", "module", "net", "network", "pipe", "pipeline", "trainer"}
GRAD_OFF_CALLS = {"no_grad", "inference_mode"}
MEMO_DECORATORS = {"cache", "lru_cache"}


def parse_json(text: str):
    return json.loads(
        text,
        object_pairs_hook=unique_keys,
        parse_constant=invalid_constant,
        parse_int=Decimal,
        parse_float=Decimal,
    )


def _check_no_symlinks_within(path: Path, stop_at: Path | None = None):
    cur = path
    while True:
        if cur.is_symlink():
            raise ValueError(f"symlink in audited path: {path}")
        if stop_at is not None and cur == stop_at:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def read_regular_text(path: Path, base: Path | None = None, allow_external: bool = False,
                      lossy: bool = False) -> str:
    if base is not None:
        root = base.resolve()
        if not path.is_absolute():
            _check_no_symlinks_within(path)
            target = root / path
        elif base in path.parents or path == base:
            _check_no_symlinks_within(path, stop_at=base)
            target = path
        elif root in path.parents or path == root:
            _check_no_symlinks_within(path, stop_at=root)
            target = path
        else:
            if path.is_symlink():
                raise ValueError(f"symlink in audited path: {path}")
            target = path
        resolved = target.resolve()
        if not allow_external and resolved != root and root not in resolved.parents:
            raise ValueError(f"path escapes project root (set allow_external_paths to permit): {path}")
    else:
        if not path.is_absolute():
            _check_no_symlinks_within(path)
        elif Path.cwd() in path.parents:
            _check_no_symlinks_within(path, stop_at=Path.cwd())
        elif path.is_symlink():
            raise ValueError(f"symlink in audited path: {path}")
        resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"expected a regular file: {path}")
    raw = resolved.read_bytes()
    if lossy:
        return raw.decode("utf-8", errors="replace")
    if b"\x00" in raw:
        raise ValueError(f"expected UTF-8 text, found a null byte: {path}")
    return raw.decode("utf-8")


def _number(value, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{label} must be a JSON number")
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _bool(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _str_list(value, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{label} must be a list of nonempty strings")
    return [item.strip() for item in value]


def _check_keys(mapping, required: set[str], optional: set[str], label: str):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a JSON object")
    unknown = set(mapping) - required - optional
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"{label} missing required key(s): {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{label} has unrecognized key(s): {', '.join(sorted(unknown))}")


# ---------------------------------------------------------------------------
# 1. Training AST & Config Audit
#
# Both `training` (owner contract) and `scan` (no contract) follow the script in
# execution order: local helpers are entered where they are called, training
# loops run twice so state left over from one step reaches the next, and every
# value remembers which modules it came from and whether gradients still flow.
# ---------------------------------------------------------------------------

UNKNOWN = type("Unknown", (), {"__bool__": lambda self: False, "__repr__": lambda self: "UNKNOWN"})()
CUT, PARTLY, LIVE = 0, 1, 2
STATEMENT_BUDGET = 10_000


def _words(identifier: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", identifier).lower()
    return {part for part in re.split(r"[^a-z0-9]+", expanded) if part}


def _dotted(node: ast.AST) -> str:
    """Source name of a plain name or attribute path, else an empty string."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join(reversed(parts + [node.id])) if isinstance(node, ast.Name) else ""


def _tail(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _identifier_words(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Name, ast.Attribute)):
            found |= _words(_tail(sub))
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            found |= _words(sub.value)
    return found


def _matches_target(chain: tuple[str, ...], target: str) -> bool:
    tokens = tuple(part for part in target.split(".") if part)
    width = len(tokens)
    return bool(tokens) and any(chain[i:i + width] == tokens for i in range(len(chain) - width + 1))


def _is_eval_name(name: str) -> bool:
    return bool(_words(name) & EVAL_WORDS)


def _held_out_name(name: str) -> bool:
    return bool(re.search(r"(?:^|_)(?:val|valid|validation|test|eval|dev|holdout)"
                          r"(?:dir|path|file|set|data|loader|ds)?(?:_|\d|$)", name.lower())) and "train" not in name.lower()


STRING_METHODS = {"startswith", "endswith", "split", "rsplit", "lower", "upper", "strip", "replace", "find", "count"}
LITERAL_CALLS = {"len": len, "int": int, "float": float, "bool": bool, "str": str, "range": range,
                 "list": list, "tuple": tuple, "set": set, "min": min, "max": max, "arange": range}
BINARY = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b if abs(a) <= 1000 and abs(b) <= 64 else UNKNOWN,
    ast.LShift: lambda a, b: a << b if 0 <= b <= 64 else UNKNOWN,
}
COMPARE = {
    ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
    ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b,
}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _literal(node: ast.AST | None, get):
    """Evaluate a side-effect-free expression, or return UNKNOWN; `get` resolves dotted names."""
    try:
        return _literal_inner(node, get)
    except (TypeError, ValueError, LookupError, ArithmeticError, AttributeError, re.error):
        return UNKNOWN


def _literal_inner(node, get):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = _dotted(node)
        return get(name) if name else UNKNOWN
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = [_literal(item, get) for item in node.elts]
        return UNKNOWN if UNKNOWN in items else items
    if isinstance(node, ast.UnaryOp):
        value = _literal(node.operand, get)
        if value is UNKNOWN:
            return UNKNOWN
        return not value if isinstance(node.op, ast.Not) else -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _literal(node.left, get), _literal(node.right, get)
        if isinstance(node.op, ast.Mult) and any(_is_number(v) and v == 0 for v in (left, right)):
            return 0
        if isinstance(node.op, ast.Add) and isinstance(left, list) and isinstance(right, list):
            return left + right
        return BINARY[type(node.op)](left, right) if _is_number(left) and _is_number(right) else UNKNOWN
    if isinstance(node, ast.BoolOp):
        values = [_literal(item, get) for item in node.values]
        decided = isinstance(node.op, ast.Or)
        if any(v is not UNKNOWN and bool(v) == decided for v in values):
            return decided
        return UNKNOWN if UNKNOWN in values else not decided
    if isinstance(node, ast.Compare):
        values = [_literal(item, get) for item in (node.left, *node.comparators)]
        if any(v is UNKNOWN for v in values):
            return UNKNOWN
        return all(COMPARE[type(op)](a, b) for op, a, b in zip(node.ops, values, values[1:]))
    if isinstance(node, ast.IfExp):
        test = _literal(node.test, get)
        return UNKNOWN if test is UNKNOWN else _literal(node.body if test else node.orelse, get)
    if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
        base, index = _literal(node.value, get), _literal(node.slice, get)
        return UNKNOWN if UNKNOWN in (base, index) else base[index]
    if isinstance(node, ast.Call) and not node.keywords:
        name = _tail(node.func)
        if name in ("any", "all") and len(node.args) == 1 and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
            return _literal_any_all(name == "any", node.args[0], get)
        args = [_literal(item, get) for item in node.args]
        if any(a is UNKNOWN for a in args):
            return UNKNOWN
        if name in ("search", "match", "fullmatch") and _dotted(node.func).startswith("re.") and len(args[0]) < 100:
            return bool(getattr(re, name)(args[0], args[1]))
        if name in STRING_METHODS and isinstance(node.func, ast.Attribute):
            text = _literal(node.func.value, get)
            args = [tuple(a) if isinstance(a, list) else a for a in args]
            return getattr(text, name)(*args) if isinstance(text, str) else UNKNOWN
        if name in LITERAL_CALLS and args and not (name in ("list", "tuple", "set") and len(args[0]) > 10_000):
            return LITERAL_CALLS[name](*args)
        if name in ("list", "tuple", "set"):
            return args[0]
    return UNKNOWN


def _literal_any_all(is_any: bool, comp, get):
    gen = comp.generators[0]
    items = _literal(gen.iter, get)
    if len(comp.generators) != 1 or gen.ifs or not isinstance(gen.target, ast.Name) or items is UNKNOWN or len(items) > 1000:
        return UNKNOWN
    results = [_literal(comp.elt, lambda name, item=item: item if name == gen.target.id else get(name)) for item in items]
    if any(r is not UNKNOWN and bool(r) == is_any for r in results):
        return is_any
    return UNKNOWN if any(r is UNKNOWN for r in results) else not is_any


class _Val:
    """What one value is known to be.

    chain: module path it names. lit: constant value. flow: {source module: (state, line, how)}.
    params: {module: amount} for parameter collections, where amount is "" (all), "shape" or "unknown" (a part).
    names: the loop variable holding each parameter's name. items: members of a literal list or tuple.
    """
    __slots__ = ("chain", "lit", "flow", "params", "names", "items", "cls")

    def __init__(self, chain=(), lit=UNKNOWN, flow=None, params=None, names=None, items=None, cls=None):
        self.chain, self.lit, self.flow, self.params = tuple(chain), lit, flow or {}, params
        self.names, self.items, self.cls = names, items, cls

    def but(self, **changes):
        fields = {name: getattr(self, name) for name in self.__slots__}
        return _Val(**{**fields, **changes})


def _add_amounts(a: str, b: str) -> str:
    """Two groups picked by name, or two picked by shape, are taken to be each other's complement."""
    return "" if "" in (a, b) else "shape" if a == b else "unknown"


def _together(vals) -> _Val:
    """Combine values used in one expression: one live route is enough to train a module."""
    flow, params, names = {}, None, None
    for val in vals:
        for key, state in val.flow.items():
            if key not in flow or state[0] > flow[key][0]:
                flow[key] = state
        if val.params is not None:
            params = dict(params or {})
            for module, amount in val.params.items():
                params[module] = _add_amounts(params[module], amount) if module in params else amount
            names = names or val.names
    return _Val(flow=flow, params=params, names=names)


def _either(a: _Val, b: _Val) -> _Val:
    """Merge a value over two branches: a route cut in one of them is only partly live."""
    if a is b:
        return a
    merged = _together([a, b])
    for key in a.flow.keys() & b.flow.keys():
        low, high = sorted((a.flow[key], b.flow[key]), key=lambda s: s[0])
        merged.flow[key] = low if low[0] == high[0] else (PARTLY, low[1] or high[1], low[2] or high[2])
    items = None
    if a.items and b.items and len(a.items) == len(b.items):
        items = [_either(x, y) for x, y in zip(a.items, b.items)]
    same = type(a.lit) is type(b.lit) and a.lit == b.lit
    return merged.but(chain=a.chain or b.chain, lit=a.lit if same else UNKNOWN, items=items, cls=a.cls or b.cls,
                      names=a.names or b.names)


def _cut(val: _Val, line: int, how: str) -> _Val:
    flow = {key: state if state[0] == CUT else (CUT, line, how) for key, state in val.flow.items()}
    return _Val(flow=flow, items=[_cut(item, line, how) for item in val.items] if val.items else None)


class _State:
    """Program state that differs between branches."""

    def __init__(self, env=None, frozen=None, enabled=(), unfrozen=None, modes=None, off=0):
        self.env, self.frozen, self.enabled = dict(env or {}), dict(frozen or {}), set(enabled)
        self.unfrozen, self.modes, self.off = dict(unfrozen or {}), dict(modes or {}), off

    def copy(self):
        return _State(self.env, self.frozen, self.enabled, self.unfrozen, self.modes, self.off)

    def merge(self, other, in_loop: bool):
        env = {**self.env, **other.env}
        for name in self.env.keys() & other.env.keys():
            env[name] = _either(self.env[name], other.env[name])
        frozen = {m: info for a, b in ((self, other), (other, self)) for m, info in a.frozen.items()
                  if m in b.frozen or m not in b.enabled}
        off = (self.off or other.off) if in_loop else (self.off and other.off)
        return _State(env, frozen, self.enabled | other.enabled, {**self.unfrozen, **other.unfrozen},
                      {**self.modes, **other.modes}, off)


OPTIMIZER_RE = re.compile(r"Adam|SGD|RMSprop|Adagrad|Adadelta|LBFGS|Adafactor|Lion|Muon|Shampoo|LAMB|Lamb(?!da)|Prodigy|Sophia|Optimizer(?!Config|Args|Names)")
NOT_TRAINED_WORDS = {"teacher", "ema", "target", "targets", "reference", "ref", "momentum", "old", "frozen", "swa", "shadow", "initial"}
CONTAINER_WORDS = CONTAINER_PREFIXES | {"my", "the", "base", "raw", "train", "student", "ddp", "wrapped", "unwrapped", "compiled", "full", "main"}
ADAPTER_RE = re.compile(r"lora|adapter|peft|ia3|prefix_tuning|soft_prompt", re.IGNORECASE)
ADAPTER_CALL_RE = re.compile(r"add_adapter|get_peft_model|LoraConfig|inject_adapter|mark_only_lora|\bLoRA")
# Calls that hand back the same module or tensor.
SAME_MODULE_METHODS = {"to", "cuda", "cpu", "half", "float", "double", "bfloat16", "type", "contiguous", "clone", "train", "eval",
                       "requires_grad_", "share_memory", "to_empty", "xpu", "mps", "compile"}
WRAPPERS = {"unwrap_model", "DDP", "DistributedDataParallel", "DataParallel", "FSDP", "FullyShardedDataParallel",
            "compile", "prepare", "prepare_model", "convert_sync_batchnorm", "script", "get_peft_model"}
# Module methods that are not a forward pass.
HOUSEKEEPING = SAME_MODULE_METHODS | {
    "parameters", "named_parameters", "modules", "named_modules", "children", "named_children", "buffers", "named_buffers",
    "state_dict", "load_state_dict", "zero_grad", "apply", "add_adapter", "save_pretrained", "from_pretrained", "add_module",
    "register_buffer", "register_forward_hook", "gradient_checkpointing_enable", "gradient_checkpointing_disable",
    "enable_gradient_checkpointing", "enable_xformers_memory_efficient_attention", "enable_input_require_grads",
    "set_attn_processor", "get_submodule", "no_sync", "print_trainable_parameters", "resize_token_embeddings", "append",
    "extend", "items", "keys", "values", "get", "configure_optimizers", "init_weights", "reset_parameters", "tokenize"}
STATE_WORDS = {"init", "reset", "get", "set", "make", "build", "create", "prepare"}      # model.init_hidden() is not a forward pass
METHOD_WORDS = STATE_WORDS | {"compute", "forward", "encode", "decode", "embed", "predict", "sample", "step", "loss", "losses"}
UNTRAINED_STEPS = {"crop", "augment", "augmentation", "augmentations", "transform", "transforms", "resize", "jitter", "blur",
                   "flip"}                # image steps such as self.global_crop(x) have no weights
RESHAPING_METHODS = {"view", "reshape", "transpose", "permute", "flatten", "squeeze", "unsqueeze", "expand", "chunk", "split",
                     "narrow", "gather", "index_select"}      # model.bank.view(4, -1) reads a weight
FINISHED_MODEL_METHODS = {"run", "generate"}      # pipeline.run() gives a finished result, not a training signal
PURE_NAMESPACES = {"torch", "F", "nn", "np", "numpy", "math"}
COLLECTORS = {"list", "tuple", "set", "iter", "chain", "from_iterable", "filter", "sorted", "reversed", "dict", "items",
              "values", "enumerate", "zip", "copy", "OrderedDict", "tqdm"}
NO_GRADIENT_ATTRS = {"shape", "dtype", "device", "ndim", "is_leaf", "grad_fn", "requires_grad", "grad", "config"}
NO_GRADIENT_CALLS = {"size", "dim", "numel", "argmax", "argmin", "argsort", "randn_like", "rand_like", "ones_like", "full_like",
                     "randint_like", "empty_like", "len", "isinstance", "print", "eq", "ne", "gt", "lt", "ge", "le", "isnan", "isfinite"}
DETACHING_CALLS = {"detach", "detach_", "item", "numpy", "tolist", "stop_gradient", "tensor", "float", "int"}
LOGGING_WORDS = {"log", "logs", "logger", "logging", "print", "save", "checkpoint", "ckpt", "write", "writer", "wandb", "tensorboard",
                 "report", "plot", "visualize", "scalar", "dump", "info", "generate", "warning", "debug"}
DATA_WORDS = {"dataset", "datasets", "data", "samples", "train", "items", "records", "splits", "shards", "examples", "loader", "dataloader"}
SCAN_DATA_WORDS = DATA_WORDS - {"data", "items", "records"}
ENTRY_METHODS = {"train", "fit", "run", "main", "forward", "training_step", "setup", "__call__", "step", "train_step", "train_epoch"}
SCAN_ENCODER_RE = re.compile(
    r"^(?:(?:text|image|vision|audio|prompt|caption)_?(?:encoder|tower|model)(?:_?\d+)?|encoder"
    r"|(?:vae|clip|t5|dino|dinov2|siglip)(?:_?(?:model|encoder|text|vision))?(?:_?\d+)?|encode(?:_\w+)?)$", re.IGNORECASE)
SCAN_MAX_CAP = 256
ML_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+(?:torch|tensorflow|jax|flax|keras|lightning|pytorch_lightning|transformers|accelerate|deepspeed)\b", re.M)
TRAINING_TEXT_RE = re.compile(r"torch|tensorflow|jax|keras|backward|requires_grad|optim|dataset|samples|splits|shards|loader|train")   # else skip the file


class _Trace:
    """Follow one Python training file and record findings; `spec` is None for a contract-free scan."""

    def __init__(self, label: str, source: str, spec: dict | None):
        self.label, self.spec = label, spec
        self.tree = ast.parse(source, filename=label)
        self.trainable = spec["trainable"] if spec else []
        self.declared_frozen = spec["frozen"] if spec else []
        self.reasons: list[str] = []
        self.notes: list[str] = []
        self.optimizers: list[tuple[int, dict, set]] = []    # line, parameters held, enclosing branches
        self.functions: dict[str, ast.AST] = {}
        self.classes: dict[str, ast.ClassDef] = {}
        self.owner_class: dict[ast.AST, ast.ClassDef] = {}
        self.lambdas: list[ast.FunctionDef] = []
        self.loaded: set[str] = set()    # names handed to a DataLoader
        self.stores: dict[str, int] = {}
        self.module_names: set[str] = set()
        self.parents: dict[str, set[tuple[str, ...]]] = {}
        self.reads_exec = bool(re.search(r"\bexec\(|\bglobals\(\)", source))   # settings may be overridden at run time
        self.clears_somewhere = bool(re.search(r"zero_grad|\.grad\b[^=\n]*=\s*None|\.grad(?:\.data)?\.zero_|clear_grad", source))
        self.imports_ml = bool(ML_IMPORT_RE.search(source))
        self._index()
        self.trainers = self._functions_that_train()
        self.stepping = {fn for fn in (*self.functions.values(), *self.owner_class) if fn.name in self.trainers or fn.name == "training_step"}
        self.budget = STATEMENT_BUDGET
        self.visited: set[ast.AST] = set()
        self.encoder_calls: dict[tuple, bool] = {}
        self.saw_backward = self.saw_step = False
        self.has_optimizer = any(re.fullmatch(r"opt|optim|optimizers?(?:_?[a-z0-9])?", name, re.IGNORECASE) for name in self.stores)
        self.lr_scheduled = self._assigns_learning_rate()
        self.zero_rates: list[tuple[int, str]] = []
        self.ever_frozen: set[str] = set()
        self.adapted: set[str] = set()   # modules given an adapter
        self.reached: set[str] = set()   # modules some loss depends on
        self.begin(_State())

    # -- indexing -----------------------------------------------------------

    def _index(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef):
                self.classes[node.name] = node
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.owner_class[item] = node
            elif isinstance(node, (ast.Name, ast.Attribute)):
                if isinstance(node.ctx, ast.Store):
                    self.stores[_tail(node)] = self.stores.get(_tail(node), 0) + 1
                name = _dotted(node)
                if isinstance(node, ast.Attribute) and node.attr in (
                        "parameters", "named_parameters", "state_dict", "requires_grad_", "train", "eval", "zero_grad"):
                    self.module_names.add(name.rpartition(".")[0])
                chain = tuple(name.split("."))
                for module in self.trainable:
                    width = module.count(".") + 1
                    if len(chain) > width and chain[-width:] == tuple(module.split(".")):
                        self.parents.setdefault(module, set()).add(chain[:-width])
            elif isinstance(node, ast.Call) and _tail(node.func) == "apply" and len(node.args) > 1:
                self.module_names.add(_dotted(getattr(node.func, "value", None)))
            elif isinstance(node, ast.Call) and _tail(node.func) == "DataLoader":
                source = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "dataset"), None)
                self.loaded.add(_tail(source))
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda) and isinstance(node.targets[0], ast.Name):
                body = ast.copy_location(ast.Return(value=node.value.body), node.value)
                self.lambdas.append(ast.copy_location(ast.FunctionDef(
                    name=node.targets[0].id, args=node.value.args, body=[body], decorator_list=[], returns=None), node))
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and _tail(node.value.func)[:1].isupper():
                self.module_names.update(_dotted(t) for t in node.targets if isinstance(t, ast.Attribute))
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node not in self.owner_class:
                self.functions[node.name] = node
        for fn in self.lambdas:
            self.functions.setdefault(fn.name, fn)
        self.assigned = {t.id: node.value for node in ast.walk(self.tree) if isinstance(node, ast.Assign)
                         for t in node.targets if isinstance(t, ast.Name) and self.stores.get(t.id) == 1}
        self.module_names.discard("")
        self.loaded.discard("")
        self.uses_adapters = any(ADAPTER_CALL_RE.search(name) for name in _identifier_names(self.tree))
        self.memoized = {
            node for node in (*self.functions.values(), *self.owner_class)
            if any(_tail(d.func if isinstance(d, ast.Call) else d) in MEMO_DECORATORS for d in node.decorator_list)}

    def _assigns_learning_rate(self) -> bool:
        """True when the file sets the "lr" of an optimizer's parameter group to something other than a constant zero."""
        groups, values = {"group", "param_group", "pg"}, {}
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.For, ast.comprehension)) and "param_groups" in _identifier_names(node.iter):
                groups |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            elif isinstance(node, ast.Assign):
                for target in (t for t in node.targets if isinstance(t, ast.Name)):
                    values.setdefault(target.id, []).append(_literal(node.value, lambda name: UNKNOWN))

        def constant(name):
            return values[name][0] if len(values.get(name, ())) == 1 else UNKNOWN
        return any(isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and target.slice.value == "lr"
                   and _identifier_names(target.value) & (groups | {"param_groups"})
                   for node in ast.walk(self.tree) if isinstance(node, ast.Assign) and _literal(node.value, constant) != 0
                   for target in node.targets)

    def _is_optimizer_step(self, call: ast.Call) -> bool:
        if _tail(call.func) != "step" or not isinstance(call.func, ast.Attribute):
            return False
        words = _identifier_words(call.func.value)
        if words & {"scheduler", "sched", "schedule", "warmup", "env", "envs", "profiler", "prof", "simulator"}:
            return False
        owner = call.func.value
        while isinstance(owner, ast.Call) and isinstance(owner.func, ast.Attribute):     # opt1_rref.rpc_sync().step()
            owner = owner.func.value
        owner = _dotted(owner)
        return bool(words & {"opt", "optim", "optimizer", "optimizers", "scaler", "engine", "trainer", "accelerator"}
                    or re.search(r"opt(?:im|imizer)?(?:[A-Z_\d]|$)", owner)
                    or (owner and owner in self.optimizer_names))

    def _functions_that_train(self) -> set[str]:
        self.optimizer_names = {
            _dotted(target) for node in ast.walk(self.tree)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and OPTIMIZER_RE.search(_tail(node.value.func))
            for target in node.targets}
        self.optimizer_names |= {
            _dotted(node.func.value) for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "zero_grad"}
        self.optimizer_names.discard("")
        self.trainers: set[str] = set()
        named = [*self.functions.items(), *((fn.name, fn) for fn in self.owner_class)]
        while True:
            grown = {name for name, fn in named if name not in self.trainers and self._trains(fn, strict=True)}
            if not grown:
                return self.trainers
            self.trainers |= grown

    def _trains(self, node: ast.AST, strict: bool = False) -> bool:
        """Does this code run a backward pass or optimizer step (or, loosely, call a trainable module)?"""
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            name = _tail(sub.func)
            if name == "backward" or self._is_optimizer_step(sub):
                return True
            if name in self.trainers and (isinstance(sub.func, ast.Name) or name not in ("step", "train", "eval")):
                return True
            if not strict and name not in HOUSEKEEPING:
                chain = tuple(_dotted(sub.func).split("."))
                if any(_matches_target(chain, module) for module in self.trainable):
                    return True
        return False

    # -- reporting ----------------------------------------------------------

    def reason(self, code: str, line: int, text: str):
        self.reasons.append(f"{code}: {self.label}:{line} {text}")

    def note(self, code: str, line: int, text: str):
        self.notes.append(f"{code}: {self.label}:{line} {text}")

    # -- running the file ---------------------------------------------------

    def begin(self, state: _State):
        """Reset everything that belongs to one entry point."""
        self.state = state
        self.state.env["__name__"] = _Val(lit="__main__")
        self.off = 0                     # line of an enclosing no_grad block
        self.training = self.eval = self.cache_miss = False
        self.guards: tuple = ()
        self.loop_id = 0
        self.stack: list[ast.AST] = []
        self.returns: list[list[_Val]] = []
        self.exits: list[list[_State]] = []
        self.naming: tuple = ()
        self.self_class = None
        self.events: list[tuple] = []    # backward / clear / step in execution order
        self.sinks: list[dict] = []
        self.fed: list[dict] = []
        self.toggled: set[str] = set()
        self.forget_optimizers()
        self.inputs: set[str] = set()              # names that hold the training inputs
        self.input_guards = 0

    def forget_optimizers(self):
        """Another method's local `model` is not the one an earlier optimizer holds."""
        self.rebuilt: dict[str, int] = {}          # modules replaced after an optimizer took their parameters
        self.first_optimizer = len(self.optimizers)
        self.optimized: set[str] = set()           # names written in the optimizer calls

    def run(self):
        self.block(self.tree.body)
        after_import = self.state
        self.finish()
        called = {_tail(node.func) for node in ast.walk(self.tree) if isinstance(node, ast.Call)}
        for cls in self.classes.values():
            methods = [fn for fn, owner in self.owner_class.items() if owner is cls and fn not in self.visited]
            if not methods:
                continue
            self.begin(after_import.copy())
            methods.sort(key=lambda fn: (fn.name != "__init__", fn.name in called and fn.name not in ENTRY_METHODS))
            for fn in methods:
                if fn in self.visited:
                    continue
                shared = fn.name in ENTRY_METHODS or fn.name.startswith(("__", "on_", "configure_"))
                before = self.state.copy()
                self.forget_optimizers()
                self.enter_root(fn, cls)
                if not shared:   # nobody here calls it, so it cannot undo a freeze
                    self.state.frozen, self.state.enabled = before.frozen, before.enabled
            self.finish()
        for fn in sorted(self.functions.values(), key=lambda fn: fn.name in called):
            if fn not in self.visited:
                self.begin(after_import.copy())
                self.enter_root(fn, None)
                self.finish()
        self.finish_file()
        return self

    def enter_root(self, fn, cls):
        me = _Val(chain=("self",), cls=cls) if cls else None
        result = self.enter(fn, [], {}, me, cls, root=True)
        words = _words(fn.name)
        if result and not self._function_evaluates(fn) and (
                fn.name in ("forward", "__call__") or words & {"loss", "losses", "train", "training", "forward"}):
            self.sinks.append(result.flow)
            if fn.name in ("training_step", "compute_loss"):     # the framework runs the backward pass on this
                self.check_loss(result.flow, plain=fn.name == "training_step")
                if fn.name == "training_step":
                    self.reach(result.flow)

    def _function_evaluates(self, fn) -> bool:
        return _is_eval_name(fn.name) and fn.name not in self.trainers

    def enter(self, fn, args, kwargs, me, cls, root=False) -> _Val | None:
        """Run a local function at its call site and return its merged return value."""
        if fn in self.stack or len(self.stack) >= 6 or self.budget <= 0 or (fn in self.memoized and not root):
            return None
        self.visited.add(fn)
        saved = (self.off, self.eval, self.guards, self.self_class, self.naming, self.exits, self.cache_miss, self.inputs, self.input_guards)
        outer = self.state.env
        env = dict(outer)
        spec = fn.args
        names = [a.arg for a in (*getattr(spec, "posonlyargs", []), *spec.args)]
        if me is not None and names and not any(_tail(d) == "staticmethod" for d in fn.decorator_list):
            env[names.pop(0)] = me
        defaults = dict(zip(names[len(names) - len(spec.defaults):], spec.defaults)) if spec.defaults else {}
        defaults.update({a.arg: d for a, d in zip(spec.kwonlyargs, spec.kw_defaults) if d is not None})
        for name in (*names, *(a.arg for a in spec.kwonlyargs)):
            env[name] = _Val(chain=(name,)) if (root and name != "return_outputs") or name not in defaults else _Val(lit=self.literal(defaults[name]))
        env.update(zip(names, args))
        env.update({k: v for k, v in kwargs.items() if k in names or k in {a.arg for a in spec.kwonlyargs}})
        self.state.env = env
        self.stack.append(fn)
        self.returns.append([])
        self.exits, self.naming, self.self_class = [], (), cls
        self.inputs = set(names) if fn in self.stepping or fn.name == "forward" else set()
        self.input_guards = len(self.guards)
        self.eval = self.eval or self._function_evaluates(fn)
        if any(self._disables_gradients(d) for d in fn.decorator_list):
            self.off = fn.lineno
        self.block(fn.body)
        returned = self.returns.pop()
        self.stack.pop()
        shared = {n for sub in ast.walk(fn) if isinstance(sub, (ast.Global, ast.Nonlocal)) for n in sub.names}
        outer = {**outer, **{k: v for k, v in self.state.env.items() if "." in k or k in shared}}
        self.state.env = outer
        self.off, self.eval, self.guards, self.self_class, self.naming, self.exits, self.cache_miss, self.inputs, self.input_guards = saved
        result = _Val()
        for index, value in enumerate(returned):
            result = value if index == 0 else _either(result, value)
        return result

    def _disables_gradients(self, node: ast.AST) -> bool:
        call = node if isinstance(node, ast.Call) else None
        name = _tail(call.func if call else node)
        flag = self._grad_flag(call) if call else UNKNOWN
        return (name in GRAD_OFF_CALLS and flag is not False) or (name == "set_grad_enabled" and flag is False)

    def _grad_flag(self, call: ast.Call):
        """The value given to set_grad_enabled(flag) or set_grad_enabled(mode=flag)."""
        node = call.args[0] if call.args else next((k.value for k in call.keywords), None)
        return self.literal(node) if node is not None else UNKNOWN

    # -- names and literals ---------------------------------------------------

    def lookup(self, name: str):
        if name in self.state.env:
            return self.state.env[name].lit
        head, _, rest = name.partition(".")
        if rest and head in self.state.env and self.stores.get(name.rpartition(".")[2], 0) <= 1:
            key = ".".join((*self.state.env[head].chain, rest))
            return self.state.env[key].lit if key in self.state.env else UNKNOWN
        return UNKNOWN

    def literal(self, node, **extra):
        return _literal(node, lambda name: extra[name] if name in extra else self.lookup(name))

    def literal_items(self, node) -> list:
        return [self.literal(item) for item in node.elts] if isinstance(node, (ast.List, ast.Tuple)) else []

    def owned(self, chain: tuple[str, ...]) -> list[str]:
        """Declared modules that a module path stands for (in a scan, the path itself)."""
        if not chain:
            return []
        if self.spec is None:
            return [".".join(chain)]
        hit = [m for m in (*self.trainable, *self.declared_frozen) if _matches_target(chain, m)]
        if hit:
            return hit
        if self.is_container(chain):
            return [*self.trainable, *(m for m in self.declared_frozen if m in self.state.frozen)]
        return [m for m in self.trainable if chain in self.parents.get(m, ())]

    def is_container(self, chain: tuple[str, ...]) -> bool:
        words = _words(chain[0])
        if words & NOT_TRAINED_WORDS:
            return False
        if all(part.lower() in CONTAINER_PREFIXES for part in chain):
            return True
        return len(chain) == 1 and (
            any(chain in found for found in self.parents.values())
            or bool(words & CONTAINER_PREFIXES) and words <= CONTAINER_WORDS)

    def is_module(self, chain: tuple[str, ...]) -> bool:
        """Scan only: does this call path look like a neural-network module?"""
        if any(_words(part) & NOT_TRAINED_WORDS for part in chain) or chain[-1] in RESHAPING_METHODS \
                or _words(chain[-1]) & (UNTRAINED_STEPS | {"num", "count"}):
            return False
        if any(".".join(chain[:end]) in self.module_names for end in range(1, len(chain) + 1)):
            return chain[0] not in ("self", "cls") or len(chain) > 1
        return chain[0] in CONTAINER_PREFIXES - {"self", "cls", "trainer"}

    # -- statements -----------------------------------------------------------

    def block(self, stmts) -> bool:
        """Run statements in order; True means control never reaches the end."""
        guards, cache_miss = self.guards, self.cache_miss
        left = False
        for stmt in stmts:
            self.budget -= 1
            if self.budget <= -STATEMENT_BUDGET or self.statement(stmt):
                left = True
                break
        self.guards, self.cache_miss = guards, cache_miss
        return left

    def statement(self, stmt) -> bool:
        if isinstance(stmt, ast.ClassDef):       # settings kept as class attributes
            outer = self.state.env
            self.state.env = dict(outer)
            self.block([item for item in stmt.body if isinstance(item, (ast.Assign, ast.AnnAssign))])
            own = {_tail(t) for item in stmt.body for t in getattr(item, "targets", [getattr(item, "target", None)])}
            self.state.env, inner = outer, self.state.env
            outer.update({f"self.{name}": inner[name] for name in own if name in inner and self.stores.get(name) == 1})
            return False
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Import, ast.ImportFrom)):
            return False
        if isinstance(stmt, (ast.Return, ast.Raise)):
            value = self.value(getattr(stmt, "value", None) or getattr(stmt, "exc", None))
            if isinstance(stmt, ast.Return) and self.returns:
                self.returns[-1].append(value)
            return True
        if isinstance(stmt, (ast.Break, ast.Continue)):
            if self.exits:
                self.exits[-1].append(self.state)
            return True
        if isinstance(stmt, ast.If):
            return self.branch(stmt)
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            self.loop(stmt)
            return False
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            saved = self.off, self.state.off
            for item in stmt.items:
                manager = item.context_expr
                value = _Val() if _tail(getattr(manager, "func", manager)) == "set_grad_enabled" else self.value(manager)
                if self._disables_gradients(manager) or value.chain == ("no_grad()",):
                    self.off = stmt.lineno
                elif _tail(getattr(manager, "func", manager)) == "enable_grad" or (
                        isinstance(manager, ast.Call) and _tail(manager.func) == "set_grad_enabled" and self._grad_flag(manager) is True):
                    self.off = self.state.off = 0
                if item.optional_vars is not None:
                    self.assign(item.optional_vars, value)
            left = self.block(stmt.body)
            self.off, self.state.off = saved
            return left
        if isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
            before = self.state.copy()
            left = self.block(stmt.body) or self.block(stmt.orelse)
            for handler in stmt.handlers:
                done = self.state
                self.state = before.copy()
                if not self.block(handler.body):
                    self.state = self.state if left else done.merge(self.state, self.training)
                    left = False
                else:
                    self.state = done
            return self.block(stmt.finalbody) or left
        if type(stmt).__name__ == "Match":
            self.value(stmt.subject)
            before, merged = self.state, None
            for case in stmt.cases:
                self.state = before.copy()
                if not self.block(case.body):
                    merged = self.state if merged is None else merged.merge(self.state, self.training)
            self.state = merged or before
            return False
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            self.assignment(stmt)
        elif isinstance(stmt, ast.AugAssign):
            self.augmented(stmt)
        elif isinstance(stmt, ast.Expr):
            call = stmt.value
            value = self.value(call)
            if isinstance(call, ast.Call) and _tail(call.func) == "set_grad_enabled":
                self.state.off = stmt.lineno if self._grad_flag(call) is False else 0
            elif isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr.endswith("_"):
                name = _dotted(call.func.value)   # x.detach_(), x.mul_(0)
                self.check_zeroed_input(stmt, [call.func.value], call, stmt.lineno)
                if value.flow and name:
                    self.bind(name, value)
        elif isinstance(stmt, (ast.Assert, ast.Delete)):
            for child in ast.iter_child_nodes(stmt):
                self.value(child)
        return False

    def branch(self, node: ast.If) -> bool:
        self.value(node.test)
        known = self.literal(node.test)
        if known is not UNKNOWN and not (self.reads_exec and any(isinstance(n, ast.Name) for n in ast.walk(node.test))):
            return self.block(node.body if known else node.orelse)
        self.check_same_split(node.test, node.body, node.orelse, node.lineno)
        modulo = any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) for n in ast.walk(node.test))
        guards, was_eval, before = self.guards, self.eval, self.state
        outcomes = []
        for truth, body in ((True, node.body), (False, node.orelse)):
            self.state = before.copy()
            self.narrow(node.test, truth)
            self.guards = guards + ((id(node), truth, modulo, node.test),)
            self.eval = was_eval or (truth and self.is_evaluation_branch(node, modulo))
            miss = self.cache_miss
            self.cache_miss = miss or (truth and any(
                isinstance(n, ast.Compare) and isinstance(n.ops[0], (ast.NotIn, ast.Is)) for n in ast.walk(node.test)))
            outcomes.append((self.block(body), self.state))
            self.cache_miss = miss
        self.eval, self.guards = was_eval, guards
        (left_body, after_body), (left_else, after_else) = outcomes
        if left_body and left_else:
            return True
        if left_body or left_else:   # the rest of this block only runs on the other side
            self.state = after_else if left_body else after_body
            self.guards = guards + ((id(node), left_else, modulo, node.test),)
        else:
            self.state = after_body.merge(after_else, self.training)
        return False

    def is_evaluation_branch(self, node: ast.If, modulo: bool) -> bool:
        """A periodic or flagged branch counts as evaluation only when its body really evaluates, logs or saves."""
        body = ast.Module(body=node.body, type_ignores=[])
        if self._trains(body, strict=True):
            return False
        for sub in ast.walk(node.test):
            if isinstance(sub, (ast.Name, ast.Attribute)) and _words(_tail(sub)) & EVAL_WORDS:
                return True
            if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not) and _tail(sub.operand) == "training":
                return True
        if not modulo:
            return False
        for sub in ast.walk(body):
            if isinstance(sub, (ast.With, ast.AsyncWith)) and any(self._disables_gradients(i.context_expr) for i in sub.items):
                return True
            if isinstance(sub, ast.Call) and _identifier_words(sub.func) & (LOGGING_WORDS | EVAL_WORDS):
                return True
        return False

    def loop(self, node):
        in_loop = not isinstance(node, ast.While)
        source = self.value(node.iter if in_loop else node.test)
        if not in_loop and self.literal(node.test) is False:
            return
        trains = not self.eval and self._trains(node)
        for sub in ast.walk(node):   # a value reassigned in the loop is not a constant inside it
            if isinstance(sub, (ast.Name, ast.Attribute)) and isinstance(sub.ctx, ast.Store):
                for name in (_dotted(sub), ".".join(self.path_of(sub))):
                    if name in self.state.env:
                        self.state.env[name] = self.state.env[name].but(lit=UNKNOWN)
        items = source.items if in_loop and source.items and len(source.items) <= 12 else None
        rounds = items or [None] * (2 if trains and self.budget > 0 else 1)
        if trains and len(rounds) == 1:
            rounds = rounds * 2
        saved = self.training, self.loop_id
        parameter_loop = source.params is not None
        if trains or not parameter_loop:
            self.loop_id = id(node)
        self.training = self.training or trains
        inputs = self.inputs, self.input_guards
        if trains and in_loop:
            self.check_early_stop(node)
            self.inputs = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            self.input_guards = len(self.guards)
            self.check_unused_input(node)
        for item in rounds:
            if in_loop:
                self.bind_loop(node.target, item or source, named=source.names is not None)
            self.exits.append([])
            left = self.block(node.body)
            states = self.exits.pop() + ([] if left else [self.state])
            for index, state in enumerate(states):
                self.state = state if index == 0 else self.state.merge(state, True)
        self.training, self.loop_id = saved
        self.inputs, self.input_guards = inputs
        if in_loop and isinstance(node.target, ast.Name) and isinstance(source.items, list):
            splits = [item.lit for item in source.items if isinstance(item.lit, str)]
            passed = [arg for stmt in node.body for sub in ast.walk(stmt) if isinstance(sub, ast.Call) for arg in sub.args]
            if "train" in splits and any(_held_out_name(split) for split in splits) and not any(
                    isinstance(arg, ast.Name) and arg.id == node.target.id for arg in passed):
                for arg in passed:
                    if isinstance(arg, ast.Constant) and arg.value == "train":
                        self.reason("validation_uses_training_data", arg.lineno, f"reads the 'train' split for every value of '{node.target.id}'")
        self.block(node.orelse)

    def bind_loop(self, target, source: _Val, named: bool):
        names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]
        if source.params is not None and names:
            for name in names:
                self.state.env[name] = _Val()
            label = names[-2] if named and len(names) > 1 else None
            self.state.env[names[-1]] = source.but(names=(label, *source.names[1:]) if label else None, items=None)
        else:
            self.assign(target, source if source.items is None or not names or len(names) > 1 or source.chain else _together(source.items))

    def narrow(self, test, truth: bool):
        """Keep only the parameters for which a filter such as `if "unet" in name` holds."""
        mentioned = {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(test) if isinstance(n, ast.Attribute)}
        for var, val in list(self.state.env.items()):
            if val.params is None or not mentioned & {var, (val.names or ("",))[0]}:
                continue
            by_name = bool(val.names) and val.names[0] in mentioned
            if by_name and self.spec is None and any(ADAPTER_RE.search(text) for text in self.filter_strings(test)):
                self.uses_adapters = True                     # adapter-only training is a normal recipe
                self.adapted.update(val.params)
                continue
            if not by_name and attrs & {"requires_grad", "grad"}:
                self.state.env[var] = val.but(params={m: a or "shape" for m, a in val.params.items()})
                continue
            kept = {}
            for module, amount in val.params.items():
                verdict = self.filter_verdict(test, val, module) if by_name else self.type_verdict(test, truth)
                if verdict is UNKNOWN:
                    kept[module] = "unknown" if by_name else max(amount, "shape")
                elif bool(verdict) == truth:
                    kept[module] = amount
            self.state.env[var] = val.but(params=kept)

    @staticmethod
    def type_verdict(test, truth):
        """Skipping normalisation layers by type is ordinary fine-tuning, not a frozen module."""
        if isinstance(test, ast.Call) and _tail(test.func) == "isinstance" and "norm" in " ".join(_identifier_words(test)):
            return not truth if truth else UNKNOWN
        return UNKNOWN

    def filter_strings(self, test) -> list[str]:
        found = [self.literal(sub) for sub in ast.walk(test)
                 if isinstance(sub, (ast.Constant, ast.Name, ast.Attribute, ast.List, ast.Tuple, ast.Set))]
        return [text for item in found for text in (item if isinstance(item, (list, tuple, set)) else [item]) if isinstance(text, str)]

    def filter_verdict(self, test, val: _Val, module: str):
        """Would a parameter that belongs to `module` pass this name filter?"""
        variable, style, inside = val.names
        literals = self.filter_strings(test)
        generic = {"bias", "weight", "norm", "layer", "layernorm", "batchnorm", "ln", "bn", "scale"}
        if self.spec is None or (inside and any(not {re.sub(r"\d+", "", w) for w in _words(t)} <= generic | {""} for t in literals)):
            return UNKNOWN               # names below one module do not repeat the module's own name
        name = module
        for text in literals:
            head, _, rest = text.strip(".").rpartition(".")
            if module in text.strip(".").split(".")[:-1]:
                return UNKNOWN   # the filter names something inside the module
            if head and rest and (module.startswith(rest) or rest.startswith(module)):
                name = f"{head}.{module}"
        return self.literal(test, **{variable: name + style})

    # -- assignments ------------------------------------------------------------

    def path_of(self, node) -> tuple[str, ...]:
        """Resolved module path of a name, attribute or constant subscript, without evaluating it."""
        if isinstance(node, ast.Name):
            val = self.state.env.get(node.id)
            return val.chain or (node.id,) if val else (node.id,)
        if isinstance(node, ast.Attribute):
            return (*self.path_of(node.value), node.attr)
        return self.path_of(node.value) if isinstance(node, ast.Subscript) else ()

    def bind(self, name: str, val: _Val):
        head, _, rest = name.partition(".")
        if rest:
            base = self.state.env.get(head)
            name = ".".join((*(base.chain if base and base.chain else (head,)), rest))
        self.state.env[name] = val

    def assign(self, target, val: _Val):
        if isinstance(target, (ast.Tuple, ast.List)):
            exact = val.items and len(val.items) == len(target.elts) and not any(isinstance(e, ast.Starred) for e in target.elts)
            for index, element in enumerate(target.elts):
                self.assign(element, val.items[index] if exact else _Val(flow=val.flow, params=val.params, names=val.names))
        elif isinstance(target, ast.Starred):
            self.assign(target.value, val)
        elif isinstance(target, (ast.Name, ast.Attribute)):
            if isinstance(target, ast.Attribute) and target.attr == "data":
                return
            if _words(_tail(target)) & {"target", "targets", "teacher"}:    # not meant to train the module it was made with
                val = val.but(flow={key: state for key, state in val.flow.items() if state[2] != "passed"})
            if _dotted(target):
                self.bind(_dotted(target), val)
        elif isinstance(target, ast.Subscript):   # batch["emb"] = x updates the whole container
            name = _dotted(target.value)
            old = self.state.env.get(".".join(self.path_of(target.value))) or self.state.env.get(name)
            if name:
                self.bind(name, _together([old or _Val(), val]).but(chain=old.chain if old else ()))

    def assignment(self, stmt):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        node, line = stmt.value, stmt.lineno
        if node is None:
            return
        simple = targets[0] if len(targets) == 1 and isinstance(targets[0], (ast.Name, ast.Attribute)) else None
        naming, self.naming = self.naming, self.path_of(targets[0]) if simple is not None else ()
        was_eval = self.eval
        self.eval = was_eval or any(_held_out_name(_tail(t)) for t in targets)
        val = self.value(node)
        self.eval, self.naming = was_eval, naming
        lit = self.literal(node)
        if simple is not None:
            self.check_setting(_tail(simple), lit, line)
            self.check_split_source(_tail(simple), node, line)
        if (self.off or self.state.off) and not isinstance(node, (ast.Name, ast.Attribute)):
            val = _cut(val, self.off or self.state.off, "runs with gradients off")
        val = val.but(lit=lit)
        if simple is not None and not val.chain and set(val.flow) <= {"?"} and val.params is None:
            val.chain = self.path_of(simple)   # `unet = load(...)`: from here on the name is the module
        self.check_zeroed_input(stmt, targets, node, line)
        if isinstance(node, ast.Call) and _tail(node.func) == "random_split" and len(node.args) > 1 and isinstance(targets[0], ast.Tuple):
            for part, size in zip(targets[0].elts, self.literal_items(node.args[1])):
                if _tail(part).strip("_") and not _held_out_name(_tail(part)):
                    self.cap(size, ast.Name(id="dataset"), line, f"random_split() cuts '{_tail(part)}'")
        if simple is not None and isinstance(node, ast.Call) and _tail(simple) in self.optimized - _identifier_names(node) and (
                _tail(node.func)[:1].isupper() or _tail(node.func) in ("from_pretrained", "from_config")):
            held = {module for _, params, _ in self.optimizers[self.first_optimizer:] for module in params}
            self.rebuilt.update((module, line) for module in held.intersection(self.owned(self.path_of(simple))))
        for target in targets:
            if isinstance(target, (ast.Attribute, ast.Subscript)) and isinstance(node, ast.Call) and _tail(node.func)[:1].isupper():
                path = self.path_of(target)       # model.fc = nn.Linear(...): the new layer is not frozen
                for name in [n for n in self.state.frozen if path and (
                        _matches_target(path, n) if self.spec else (".".join(path) + ".").startswith(n + "."))]:
                    self.state.frozen.pop(name)
            if isinstance(target, ast.Attribute) and target.attr == "requires_grad":
                self.set_requires_grad(self.value(target.value), lit, line, node)
            elif isinstance(target, ast.Attribute) and target.attr == "grad" and lit is None:
                self.clear(_dotted(target.value), line, self.value(target.value))
            elif isinstance(target, ast.Subscript) and self.literal(target.slice) == "lr" and self.is_zero(lit):
                if any(not g[2] for g in self.guards):
                    self.note("zero_learning_rate", line, "sets a parameter group's learning rate to 0 on some steps; confirm that is intended")
                else:
                    self.zero_rates.append((line, "sets a parameter group's learning rate to 0"))
            else:
                wrapped = {}
                if isinstance(node, ast.Call):   # model = setup(model): still the same module
                    wrapped = {a.id: self.state.env[a.id] for a in node.args if isinstance(a, ast.Name) and a.id in self.state.env
                               and ".".join(self.state.env[a.id].chain) in self.module_names}
                self.assign(target, val)
                for leaf in (n.id for n in ast.walk(target) if isinstance(n, ast.Name)):
                    if leaf in wrapped and _tail(node.func) != "deepcopy":
                        self.state.env[leaf] = wrapped[leaf]

    def augmented(self, stmt: ast.AugAssign):
        val, line = self.value(stmt.value), stmt.lineno
        self.check_zeroed_input(stmt, [stmt.target], stmt.value, line)
        old = self.value(stmt.target)
        zero = isinstance(stmt.op, ast.Mult) and self.is_zero(self.literal(stmt.value))
        if zero and isinstance(stmt.target, ast.Attribute) and stmt.target.attr == "grad":
            self.clear(_dotted(stmt.target.value), line, self.value(stmt.target.value))
        elif isinstance(stmt.target, ast.Attribute) and stmt.target.attr == "requires_grad":
            if self.literal(stmt.value) is False and isinstance(stmt.op, ast.BitAnd):
                self.set_requires_grad(self.value(stmt.target.value), False, line)
        elif zero:
            self.assign(stmt.target, _cut(old, line, "is multiplied by zero"))
        else:
            self.assign(stmt.target, _together([old, val]).but(chain=old.chain))

    def zeroes(self, node) -> bool:
        """Is this expression all zeros whatever its input was?"""
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, ast.Mult) and (
                self.is_zero(self.literal(node.left)) or self.is_zero(self.literal(node.right)) or self.zeroes(node.left) or self.zeroes(node.right))
        if not isinstance(node, ast.Call):
            return False
        name = _tail(node.func)
        if name in SAME_MODULE_METHODS and isinstance(node.func, ast.Attribute):
            return self.zeroes(node.func.value)
        return name in ("zeros_like", "zeros", "new_zeros", "zero_") or (
            name in ("full_like", "fill_", "mul", "mul_") and bool(node.args) and self.is_zero(self.literal(node.args[-1])))

    def check_zeroed_input(self, stmt, targets, node, line: int):
        """Inputs of a training step that are overwritten with zeros on every pass; one behind a test may be dropout."""
        def head(expr):
            while isinstance(expr, (ast.Attribute, ast.Subscript, ast.Call)):
                expr = expr.func if isinstance(expr, ast.Call) else expr.value
            return expr.id if isinstance(expr, ast.Name) else ""

        source = node.elts if isinstance(node, ast.Tuple) else [node]
        if self.inputs.intersection(map(head, source)):      # x, y = batch; x = batch["x"].to(device)
            self.inputs.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
        if self.eval or len(self.guards) > self.input_guards:
            return
        for target in targets:
            name = head(target)
            zero = self.is_zero(self.literal(node)) and isinstance(stmt.op, ast.Mult) if isinstance(stmt, ast.AugAssign) else (
                self.zeroes(node) and name in _identifier_names(node))
            if zero and name in self.inputs:
                self.reason("training_input_zeroed", line, f"overwrites the training input '{name}' with zeros on every step")

    def check_unused_input(self, node):
        """A step that reads a batch input only to make zeros of its shape has dropped that input."""
        parent = {child: item for stmt in node.body for item in ast.walk(stmt) for child in ast.iter_child_nodes(item)}
        for name in self.inputs:
            zeroed = used = 0
            for load in (n for n in parent if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)):
                up, zero = load, False
                while isinstance(up, ast.expr) and not zero:
                    zero = self.zeroes(up)
                    up = parent[up]
                near = parent[load]
                if zero:
                    zeroed = zeroed or load.lineno
                elif not (isinstance(near, ast.Attribute) and near.attr in NO_GRADIENT_ATTRS | {"size"}) and not (
                        isinstance(up, ast.Assign) and name in {_tail(t) for t in up.targets}):    # y = y.to(device)
                    used += 1
            if zeroed and not used:
                self.reason("training_input_zeroed", zeroed, f"uses the training input '{name}' only to make zeros of its shape")

    @staticmethod
    def is_zero(value) -> bool:
        return _is_number(value) and abs(value) < 1e-12

    # -- expressions ------------------------------------------------------------

    def value(self, node) -> _Val:
        if node is None or isinstance(node, (ast.Lambda, ast.Slice)):
            return _Val()
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant):
            return _Val(lit=node.value)
        if isinstance(node, ast.Name):
            return self.state.env.get(node.id) or _Val(chain=(node.id,))
        if isinstance(node, ast.Attribute):
            base = self.value(node.value)
            chain = (*base.chain, node.attr) if base.chain else ()
            key = ".".join(chain)
            if key in self.state.env:
                return self.state.env[key]
            if node.attr == "data":
                return _cut(base, line, "is read through .data")
            return _Val(chain=chain, flow={} if node.attr in NO_GRADIENT_ATTRS else base.flow)
        if isinstance(node, ast.Subscript):
            self.check_slice(node, line)
            base = self.value(node.value)
            self.value(node.slice)
            index = self.literal(node.slice)
            if base.items and isinstance(index, int) and -len(base.items) <= index < len(base.items):
                return base.items[index]
            params = base.params and dict.fromkeys(base.params, "unknown") if isinstance(node.slice, ast.Slice) else base.params
            chain = (*base.chain, index) if base.chain and isinstance(index, str) else base.chain
            return base.but(chain=chain, params=params, items=None, lit=UNKNOWN, cls=None)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            left, right = self.value(node.left), self.value(node.right)
            if isinstance(node.op, ast.Sub) and left.params is not None and right.params is not None:
                return left.but(params={m: a for m, a in left.params.items() if m not in right.params})
            both = _together([left, right])
            if isinstance(node.op, ast.Mult) and (self.is_zero(self.literal(node.left)) or self.is_zero(self.literal(node.right))):
                return _cut(both, line, "is multiplied by zero")
            if left.items is not None and right.items is not None:
                both.items = [*left.items, *right.items]
            return both
        if isinstance(node, ast.IfExp):
            self.value(node.test)
            known = self.literal(node.test)
            if known is not UNKNOWN and not self.reads_exec:
                return self.value(node.body if known else node.orelse)
            self.check_same_split(node.test, node.body, node.orelse, line)
            return _either(self.value(node.body), self.value(node.orelse))
        if isinstance(node, ast.Compare):
            for child in (node.left, *node.comparators):
                self.value(child)
            return _Val()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = [self.value(item) for item in node.elts]
            return _together(items).but(items=items, lit=self.literal(node))
        if isinstance(node, ast.Dict):
            keys = [self.literal(k) if k is not None else UNKNOWN for k in node.keys]
            if "params" in keys and "lr" in keys and self.is_zero(self.literal(node.values[keys.index("lr")])):
                self.zero_rates.append((line, "gives a parameter group a learning rate of 0"))
            for key, item in zip(keys, node.values):
                if isinstance(key, str):
                    self.check_setting(key, self.literal(item), line)
            items = [self.value(item) for item in node.values]
            return _together(items).but(items=items if any(item.chain for item in items) else None)
        if isinstance(node, ast.NamedExpr):
            val = self.value(node.value)
            self.assign(node.target, val)
            return val
        return _together([self.value(child) for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)])

    def comprehension(self, node) -> _Val:
        saved = self.state.env
        self.state.env = dict(saved)
        for gen in node.generators:
            source = self.value(gen.iter)
            self.bind_loop(gen.target, source, named=source.names is not None)
            for test in gen.ifs:
                self.value(test)
                self.narrow(test, True)
        if isinstance(node, ast.DictComp):
            self.value(node.key)
            result = self.value(node.value)
        else:
            result = self.value(node.elt)
        self.state.env = saved
        return result.but(chain=(), items=None, cls=None, lit=UNKNOWN)

    # -- calls --------------------------------------------------------------------

    def call(self, node: ast.Call) -> _Val:
        func, line = node.func, node.lineno
        receiver = self.value(func.value) if isinstance(func, ast.Attribute) else _Val()
        target = self.value(func) if not isinstance(func, ast.Attribute) else receiver
        name = _tail(func)
        chain = (*receiver.chain, name) if isinstance(func, ast.Attribute) else target.chain
        known = self.state.env.get(".".join(chain)) if self.spec is None else None
        if known and known.chain and ".".join(known.chain) in self.module_names:
            chain = known.chain              # self.model = net: self.model(x) runs the module that the optimizer knows as net
        name = chain[-1] if chain else name
        naming, was_eval = self.naming, self.eval
        self.naming = ()
        # What is only printed, logged or saved does not have to keep its gradient or its full size.
        if _identifier_words(func) & LOGGING_WORDS and name != "backward":
            self.eval = True
        args = [self.value(arg.value if isinstance(arg, ast.Starred) else arg) for arg in node.args]
        kwargs = {}
        for keyword in node.keywords:
            self.eval = was_eval or bool(keyword.arg and _held_out_name(keyword.arg))
            kwargs[keyword.arg or "**"] = self.value(keyword.value)
        self.eval, self.naming = was_eval, naming
        literal_args = [self.literal(arg) for arg in node.args]
        options = {k.arg: self.literal(k.value) for k in node.keywords if k.arg}
        everything = _together([receiver, _Val(flow=target.flow), *args, *kwargs.values()])

        self.check_call(node, name, chain, literal_args, options, line)
        if ADAPTER_CALL_RE.search(name):
            self.adapted.update(m for val in (receiver, *args, *kwargs.values()) for m in self.owned(val.chain))
        if name in GRAD_OFF_CALLS and self._disables_gradients(node):
            return _Val(chain=("no_grad()",))
        if name in ("getattr", "get_submodule") and any(isinstance(lit, str) for lit in literal_args[:2]):
            base = args[0] if name == "getattr" else receiver
            part = literal_args[1 if name == "getattr" else 0]
            return base.but(chain=(*base.chain, *str(part).split(".")), items=None, cls=None, lit=UNKNOWN)
        if name in ("setattr", "__setattr__") and "requires_grad" in literal_args:
            self.set_requires_grad(args[0] if name == "setattr" else receiver, literal_args[-1], line, node.args[-1])
            return _Val()
        if name == "requires_grad_":
            flag = literal_args[0] if literal_args else options.get("requires_grad", True)
            self.set_requires_grad(receiver, flag, line, node.args[0] if node.args else None)
            return receiver
        if name in ("train", "eval") and isinstance(func, ast.Attribute):
            handled = self.enter_method(receiver, name, args, kwargs)
            if handled is not None:
                return handled
            mode = literal_args[0] if literal_args else options.get("mode", True)
            self.set_mode(receiver, name == "eval" or mode is False, line)
            return receiver
        if name in ("parameters", "named_parameters", "children", "named_children", "modules", "named_modules") and isinstance(func, ast.Attribute):
            return self.parameters_of(receiver, name)
        if name == "map" and isinstance(func, ast.Name) and len(args) == 2 and args[1].params is not None:
            return self.apply_function(node.args[0], [args[1]]) or _Val()
        if name == "apply" and isinstance(func, ast.Attribute) and len(node.args) == 1 and receiver.chain:   # module.apply(fn)
            self.apply_function(node.args[0], [self.parameters_of(receiver, "modules").but(chain=receiver.chain)])
            return receiver
        if name == "backward":
            if receiver.cls is not None and self.find_method(receiver.cls, name):
                self.enter_method(receiver, name, args, kwargs)
            else:
                self.backward(everything.flow, line)
            return _Val()
        if name == "zero_grad" or (name in ("zero_", "fill_", "mul_") and isinstance(func, ast.Attribute) and "grad" in _dotted(func.value).split(".")[1:]
                                   and (name == "zero_" or self.is_zero(literal_args[0] if literal_args else UNKNOWN))):
            self.clear(_dotted(func.value) if isinstance(func, ast.Attribute) else "", line, receiver)
            return _Val()
        if self._is_optimizer_step(node):
            self.run_callbacks(node)
            owner = _dotted(func.value)
            if "scaler" in _words(owner) and node.args:
                owner = _dotted(node.args[0])
            self.events.append(("step", owner, line, self.guards, self.loop_id))
            self.saw_step = True
            return _Val()
        if OPTIMIZER_RE.search(name) and name not in self.classes and name[:1].isupper() or chain[-2:-1] == ("optim",):
            return self.optimizer(node, args, kwargs, options, line)
        if name == "add_param_group":
            self.optimizers.append((line, everything.params if everything.params is not None else {"?": "unknown"}, self.branches()))
            return _Val()
        if name in WRAPPERS and args and not (isinstance(func, ast.Attribute) and name == "compile" and receiver.flow):
            if name == "prepare" and len(args) > 1:
                return _together(args).but(items=args)
            return args[0]
        if name in SAME_MODULE_METHODS and isinstance(func, ast.Attribute):
            return receiver.but(lit=UNKNOWN)
        if name in ("append", "extend", "insert", "update", "add") and isinstance(func, ast.Attribute) and _dotted(func.value):
            if any(a.flow or a.params is not None for a in (*args, *kwargs.values())):
                self.bind(_dotted(func.value), everything.but(chain=receiver.chain if len(receiver.chain) > 1 else ()))

        if name.endswith("Trainer") or any(_tail(base).endswith("Trainer") for base in getattr(self.classes.get(name), "bases", ())):
            if kwargs.get("model", _Val()).chain:      # it optimizes every parameter that requires gradients
                self.optimizers.append((line, dict.fromkeys(self.owned(kwargs["model"].chain), ""), self.branches()))
            source = {k.arg: ast.dump(k.value) for k in node.keywords}
            if "train_dataset" in source and source["train_dataset"] == source.get("eval_dataset"):
                self.reason("validation_uses_training_data", line, "evaluates on the training dataset")
        if (self.off or self.state.off) and name.endswith("_") and not name.endswith("__") and receiver.chain \
                and name not in ("detach_", "zero_", "fill_") \
                and not (name == "mul_" and any(self.is_zero(lit) for lit in literal_args)):
            return receiver                  # weight.copy_(x) without gradients updates a weight and cuts nothing
        inlined = self.enter_local(func, receiver, target, chain, args, kwargs, naming)
        result = self.outputs(node, name, chain, receiver, args, kwargs, everything, literal_args, line, inlined)
        if (self.off or self.state.off) and result.flow:
            result = _cut(result, self.off or self.state.off, "runs with gradients off")
        return result

    def enter_local(self, func, receiver, target, chain, args, kwargs, naming) -> _Val | None:
        """Enter a function, class or method defined in this file."""
        if isinstance(func, ast.Name) and target.cls is None:
            if func.id in self.functions and (len(target.chain) == 1):
                return self.enter(self.functions[func.id], args, kwargs, None, self.self_class)
            if func.id in self.classes:
                cls = self.classes[func.id]
                me = _Val(chain=naming or ("self",), cls=cls)
                init = self.find_method(cls, "__init__")
                if init is not None:
                    self.enter(init, args, kwargs, me, cls)
                return me
        if isinstance(func, ast.Attribute):
            entered = self.enter_method(receiver, func.attr, args, kwargs)
            if entered is not None:
                return entered
        callee = self.state.env.get(".".join(chain)) if isinstance(func, ast.Attribute) else target
        if callee is not None and callee.cls is not None:
            return self.enter_method(callee, "forward", args, kwargs) or self.enter_method(callee, "__call__", args, kwargs)
        return None

    def find_method(self, cls, name, depth=0):
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name:
                return item
        for base in cls.bases:
            if _tail(base) in self.classes and depth < 5:
                found = self.find_method(self.classes[_tail(base)], name, depth + 1)
                if found is not None:
                    return found
        return None

    def enter_method(self, receiver: _Val, name: str, args, kwargs) -> _Val | None:
        method = self.find_method(receiver.cls, name) if receiver.cls is not None else None
        return self.enter(method, args, kwargs, receiver, receiver.cls) if method is not None else None

    def apply_function(self, func, given: list[_Val]) -> _Val | None:
        """Result of a lambda, local function or torch function that is passed as an argument."""
        if isinstance(func, ast.Lambda):
            saved = self.state.env
            self.state.env = {**saved, **dict(zip((a.arg for a in func.args.args), given))}
            result = self.value(func.body)
            self.state.env = saved
            return result
        if _tail(func) == "zeros_like":
            return _cut(_together(given), func.lineno, "is replaced by zeros")
        local = self.functions.get(_dotted(func))
        return self.enter(local, given, {}, None, self.self_class) if local is not None else None

    def run_callbacks(self, node: ast.Call):
        for arg in (*node.args, *(k.value for k in node.keywords)):
            if isinstance(arg, ast.Name) and arg.id in self.functions and arg.id not in self.state.env:
                result = self.enter(self.functions[arg.id], [], {}, None, self.self_class, root=self.functions[arg.id] not in self.memoized)
                if result and _tail(node.func) in ("grad", "value_and_grad"):
                    self.sinks.append(result.flow)

    def outputs(self, node, name, chain, receiver, args, kwargs, everything, literal_args, line, inlined) -> _Val:
        """Gradient flow and parameters of a call's result."""
        if inlined is None:
            self.run_callbacks(node)
        if name in ("zeros_like", "new_zeros", "zero_") or (name == "fill_" and self.is_zero(literal_args[0] if literal_args else UNKNOWN)):
            return _cut(everything, line, "is replaced by zeros")
        if name in ("mul", "mul_", "multiply") and any(self.is_zero(lit) for lit in literal_args):
            return _cut(everything, line, "is multiplied by zero")
        if name in DETACHING_CALLS and (len(chain) > 1 or isinstance(node.func, ast.Attribute) or name in ("float", "int")):
            return _cut(everything, line, "is detached" if "detach" in name or name == "stop_gradient" else f"is turned into a plain value by {name}()")
        if name in NO_GRADIENT_CALLS:
            return _Val()
        if inlined is not None and name in self.classes:
            return inlined               # a new object, not a tensor computed from its arguments
        builds = name[:1].isupper() and name not in ("Variable", "Parameter") and ".".join(chain) not in self.module_names
        if inlined is None and (builds or name in ("from_pretrained", "from_config", "deepcopy")):
            return _Val(flow={"?": (LIVE, line, "")})
        flow = dict(inlined.flow if inlined is not None else everything.flow)
        modules = self.called_modules(chain, node)
        if not modules and inlined is None and name not in COLLECTORS:   # diffusion.training_losses(model, x), checkpoint(block, x)
            modules = [m for arg in (*args, *kwargs.values()) if arg.chain and arg.chain != ("self",) and set(arg.flow) <= {"?"}
                       and (len(arg.chain) > 1 or arg.chain[0] in self.module_names) for m in self.modules_at(arg.chain)]
        if modules and not self.eval:
            self.fed.append(everything.flow)
        passed = bool(modules) and modules != self.called_modules(chain, node)
        for module in modules:   # calling the whole model does not revive a part whose cut output is passed in
            if module not in flow or self.spec is None or _matches_target(chain, module.split(".")[-1]):
                flow[module] = (LIVE, line, "passed" if passed else "")
        flow.update({key: (LIVE, line, "") for key in self.encoder_keys(node, name, chain, line)})
        if inlined is not None:
            return inlined.but(flow=flow, chain=inlined.chain if inlined.cls is not None else ())
        params = everything.params if name in COLLECTORS else None
        if params and name == "filter" and "requires_grad" in ast.dump(node.args[0]):
            params = {m: a or "shape" for m, a in params.items()}
        if receiver.items and name in ("items", "values"):
            return _Val(items=[_Val(items=[_Val(), item]) for item in receiver.items] if name == "items" else receiver.items)
        items = args[0].items if name in ("list", "tuple", "iter", "reversed", "sorted") and args else None
        if not flow or (chain and chain[0] not in PURE_NAMESPACES):
            flow["?"] = (LIVE, line, "")     # an unknown callable may have parameters of its own
        return _Val(flow=flow, params=params, names=everything.names if params is not None else None, items=items)

    def called_modules(self, chain, node) -> list[str]:
        applied = chain[-1:] == ("apply",) and len(node.args) > 1      # flax: module.apply(params, x)
        if not chain or (chain[-1] in HOUSEKEEPING and not applied):
            return []
        path = chain[:-1] if applied or chain[-1] == "forward" else chain
        return self.modules_at(path)

    def modules_at(self, path) -> list[str]:
        """Modules behind a call path; reading a shape or building a fresh hidden state is not a forward pass."""
        stateful = bool(path) and (path[-1] in NO_GRADIENT_ATTRS or bool(
            _words(path[-1]) & STATE_WORDS))
        if self.spec is None:
            return [".".join(path)] if path and not stateful and self.is_module(path) else []
        direct = [m for m in self.trainable if _matches_target(path, m)]
        if direct:                       # also follow a part such as transformer.wte on its own
            return direct if stateful or any(path[-m.count(".") - 1:] == tuple(m.split(".")) for m in direct) else [*direct, ".".join(path)]
        return list(self.trainable) if path and self.is_container(path) else []

    def parameters_of(self, receiver: _Val, method: str) -> _Val:
        style = "" if "children" in method or "modules" in method else ".0.weight"
        inside = bool(receiver.chain) and any(_matches_target(receiver.chain, m) for m in self.trainable)
        names = ("", style, inside) if method.startswith("named") else None
        if receiver.params is not None:
            return receiver.but(names=names, items=None)
        found = dict.fromkeys(self.owned(receiver.chain), "")
        if self.spec and not found and len(receiver.chain) <= 1:
            found = {"?": "unknown"}     # an unresolved object: it may or may not hold the modules
        keep_chain = receiver.chain if not style else ()
        return _Val(chain=keep_chain, params=found, names=names)

    # -- training events ------------------------------------------------------------

    def branches(self) -> set[int]:
        return {guard[0] for guard in self.guards}

    def set_requires_grad(self, val: _Val, flag, line: int, node=None):
        by_name = node is not None and val.names and val.names[0] and any(
            isinstance(n, ast.Name) and n.id == val.names[0] for n in ast.walk(node))
        if val.params is None and not val.chain:
            return
        targets = val.params if val.params is not None else dict.fromkeys(self.owned(val.chain), "")
        filtered = [g for g in self.guards if val.names and any(isinstance(n, ast.Name) and n.id == val.names[0] for n in ast.walk(g[3]))]
        for module, amount in targets.items():
            verdict = self.filter_verdict(node, val, module) if by_name and flag is UNKNOWN else flag
            if verdict is UNKNOWN and not by_name:
                continue
            if verdict is UNKNOWN or not verdict:
                part = "unknown" if verdict is UNKNOWN or (filtered and self.spec is None) else amount
                self.ever_frozen.add(module)
                self.state.frozen[module] = (line, part, self.branches())
                self.state.enabled.discard(module)
                self.state.unfrozen.pop(module, None)
            else:
                if module in self.state.frozen and self.training:
                    self.toggled.add(module)
                if module in self.declared_frozen and (module in self.state.frozen or val.chain or len(targets) == 1):
                    self.state.unfrozen[module] = line
                self.state.frozen.pop(module, None)
                self.state.enabled.add(module)
                if self.spec is None:     # enabling a part of a frozen model
                    for name in [n for n in self.state.frozen if n.startswith(module + ".") or module.startswith(n + ".")]:
                        self.state.frozen.pop(name)

    def set_mode(self, val: _Val, evaluating: bool, line: int):
        for module in (val.params if val.params is not None else self.owned(val.chain)):
            if evaluating:
                self.state.modes[module] = (line, self.training)
            else:
                for name in [n for n in self.state.modes if n == module or (self.spec is None and n.startswith(module + "."))]:
                    self.state.modes.pop(name)

    def clear(self, owner: str, line: int, val: _Val):
        tests = " ".join(ast.dump(g[3]) for g in self.guards)
        if re.search(r"isnan|isinf|isfinite", tests):
            return
        partial = val.params is not None and any(amount for amount in val.params.values())
        self.events.append(("clear", owner, line, self.guards, self.loop_id, partial))

    def check_loss(self, flow: dict, plain: bool):
        """`plain`: a loss made of plain numbers is a mistake here, and not only a value to report."""
        if flow and all(state[0] == CUT for state in flow.values()) and any(
                "plain value" not in state[2] or (plain and key != "?") for key, state in flow.items()):
            _, line, how = max(flow.values(), key=lambda state: state[1])
            self.reason("detached_loss", line, f"the loss {how} before the backward pass, so nothing learns from it")

    def reach(self, flow: dict) -> set[str]:
        """Note the modules this loss trains; a loss function is not a model the optimizer could hold."""
        reached = {key for key, state in flow.items() if isinstance(key, str) and key != "?" and state[0] != CUT}
        self.reached |= {key for key in reached if not _words(key.rpartition(".")[2]) & {"loss", "crit", "criterion", "objective"}}
        return reached

    def backward(self, flow: dict, line: int):
        self.saw_backward = True
        self.events.append(("backward", "", line, self.guards, self.loop_id))
        self.sinks.append(flow)
        off = self.off or self.state.off
        if off:
            self.reason("gradients_disabled", off, "turns gradients off and the backward pass runs while they are off")
        else:
            self.check_loss(flow, plain=True)
        reached = self.reach(flow)
        for module, built in self.rebuilt.items():
            if any(name == module or name.startswith(module + ".") for name in reached):
                self.reason("optimizer_misses_model", built, f"replaces '{module}' after the optimizer took its parameters, so the new one never trains")
        for module, (mode_line, in_loop) in self.state.modes.items():
            if self.spec is not None:
                if module in self.trainable:
                    self.reason("eval_mode_trainable_module", mode_line, f"leaves trainable '{module}' in eval() mode while it trains")
            elif self.is_trained(module) and any(name == module or name.startswith(module + ".") for name in reached):
                report = self.reason if in_loop else self.note
                report("eval_mode_in_training", mode_line, f"leaves '{module}' in eval() mode while it trains")
        for key in flow:
            if isinstance(key, tuple):
                self.encoder_calls[key[1:]] = True

    def optimizer(self, node, args, kwargs, options, line) -> _Val:
        given = args[0] if args else kwargs.get("params", _Val())
        params = given.params if given.params is not None else {"?": "unknown"}
        self.optimizers.append((line, params, self.branches()))
        self.optimized |= _identifier_names(node)
        self.rebuilt = {} if "?" in params else {m: at for m, at in self.rebuilt.items() if m not in params}
        rate = options.get("lr", options.get("learning_rate", self.literal(node.args[1]) if len(node.args) > 1 else UNKNOWN))
        if self.is_zero(rate):
            self.zero_rates.append((line, "creates the optimizer with a learning rate of 0"))
        if self.spec is not None:
            for module in params:
                if module in self.declared_frozen and module not in self.state.frozen:
                    self.reason("unfrozen_frozen_module", line, f"passes declared-frozen '{module}' to the optimizer without freezing it")
        else:
            for module, amount in params.items():
                if amount == "unknown" and module != "?" and not self.uses_adapters:
                    self.note("selective_grad_freeze", line, f"gives the optimizer only some parameters of '{module}', picked by name; confirm that is intended")
        return _Val()

    def encoder_keys(self, node, name, chain, line) -> list[tuple]:
        """Record a frozen-encoder call made inside a training step; returns its flow keys."""
        if not self.training or self.cache_miss or not chain or name in HOUSEKEEPING:
            return []
        if self.spec is not None:
            found = [t for t in self.spec["cached_calls"] if _matches_target(chain, t)]
        else:
            is_encoder = any(SCAN_ENCODER_RE.match(part) for part in chain[-2:]) and (len(chain) > 1 or chain[0] != "encode")
            is_encoder = is_encoder and (chain[-1].lower() != "clip" or ".".join(chain) in self.module_names)   # x.clip(0, 1)
            text = "token" in ".".join(chain).lower() or not node.args or isinstance(self.literal(node.args[0]), str)
            found = [".".join(chain)] if is_encoder and not text and name not in self.functions else []
        keys = [("encoder", target, line, chain) for target in found]
        for key in keys:
            self.encoder_calls[key[1:]] = self.encoder_calls.get(key[1:], False) or not self.eval
        return keys

    # -- size and data checks -----------------------------------------------------------

    def check_setting(self, name: str, value, line: int):
        if self.spec is None or self.eval or not _is_number(value) or value <= 0 or _held_out_name(name):
            return
        words = _words(name)
        floor = self.spec["min_samples"]
        if floor is not None and value < floor and _is_sample_key(name):
            self.reason("sample_starvation", line, f"sets '{name}={value}' < min_samples {floor}")
        floor = self.spec["min_resolution"]
        if floor is not None and value < floor and words & {"resolution", "image", "img", "crop", "resize"} and words & {"resolution", "size", "max"}:
            self.reason("resolution_starvation", line, f"sets '{name}={value}' < min_resolution {floor}")

    def cap(self, count, node, line: int, what: str, unit: str = ""):
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0 or self.eval:
            return
        words = _identifier_words(node) | {w for part in self.naming for w in _words(part)}
        if self.loaded & (_identifier_names(node) | set(self.naming)):
            words |= {"dataset"}
        if words & EVAL_WORDS - {"sample", "sampling"} and "train" not in words:
            return
        if self.spec is None:
            if count <= SCAN_MAX_CAP and words & SCAN_DATA_WORDS:
                self.reason("hardcoded_data_cap", line, f"{what} to {count}{unit or ' items'}")
        elif self.spec["min_samples"] is not None and count < self.spec["min_samples"] and words & DATA_WORDS:
            self.reason("sample_starvation", line, f"{what} to {count}{unit} < min_samples {self.spec['min_samples']}")

    def slice_length(self, piece: ast.Slice):
        low, high = self.literal(piece.lower) if piece.lower else 0, self.literal(piece.upper) if piece.upper else None
        step = self.literal(piece.step) if piece.step else 1
        if isinstance(low, int) and isinstance(high, int) and 0 <= low < high:
            return len(range(low, high, step if isinstance(step, int) and step > 0 else 1))
        return -low if isinstance(low, int) and low < 0 and high is None else UNKNOWN

    def count_of(self, node):
        """Number of indices in range(N), indices[:N], [0, 1, 2] and similar."""
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            return self.slice_length(node.slice)
        if isinstance(node, ast.Name) and node.id in self.assigned and self.literal(node) is UNKNOWN:
            node = self.assigned[node.id]
        if isinstance(node, ast.Call) and _tail(node.func) in ("range", "arange", "list", "sorted", "min") and node.args:
            sizes = [self.count_of(arg) for arg in node.args]
            known = [size for size in sizes if isinstance(size, int)]
            if known and (len(sizes) == 1 or _tail(node.func) == "min"):       # range(min(len(data), 64))
                return min(known)
        found = self.literal(node)
        return len(found) if isinstance(found, (list, range, tuple, set)) else found if isinstance(found, int) else UNKNOWN

    def check_slice(self, node: ast.Subscript, line: int):
        if isinstance(node.slice, ast.Slice) and not self.training and _dotted(node.value):
            name = ".".join(self.naming) or _dotted(node.value)
            self.cap(self.slice_length(node.slice), node.value, line, f"slices '{name}'")

    def check_call(self, node: ast.Call, name: str, chain, literals, options, line: int):
        args = node.args
        first = literals[0] if literals else UNKNOWN
        if name == "Subset" and len(args) > 1:
            self.cap(self.count_of(args[1]), node, line, "Subset cuts the data")
        elif name == "SubsetRandomSampler" and args:
            self.cap(self.count_of(args[0]), ast.Name(id="dataset"), line, "SubsetRandomSampler cuts the data")
        elif name == "select" and args and isinstance(node.func, ast.Attribute):
            self.cap(self.count_of(args[0]), node.func.value, line, "select() cuts the data")
        elif name == "islice" and len(args) > 1:
            stop = literals[1] if len(args) == 2 else UNKNOWN if UNKNOWN in literals[1:3] or None in literals[1:3] else literals[2] - literals[1]
            self.cap(stop, args[0], line, "islice() cuts the data")
        elif name in ("take", "head", "sample") and isinstance(node.func, ast.Attribute) and not self.training:
            is_random = _dotted(node.func.value) == "random"
            count = (literals[1] if len(literals) > 1 else UNKNOWN) if is_random else options.get("n", first)
            self.cap(count, args[0] if is_random and args else node.func.value, line, f"{name}() cuts the data")
        elif name in ("RandomSampler", "WeightedRandomSampler") and "num_samples" in options:
            self.cap(options["num_samples"], node, line, f"{name} cuts the data")
        for text in (*literals, *options.values()):
            found = re.fullmatch(r"\s*train\[:(\d+)(%?)\]\s*", text) if isinstance(text, str) else None
            if found and (not found.group(2) or int(found.group(1)) <= 10):
                self.cap(int(found.group(1)), node, line, "the split string cuts the training data", found.group(2))
        if self.spec is not None:
            self.check_resize(node, name, literals, options, line)
            for key, value in options.items():
                if key != "num_samples":     # torch.multinomial(p, num_samples=1) and samplers
                    self.check_setting(key, value, line)
            if name == "add_argument" and isinstance(first, str) and "default" in options:
                self.check_setting(first.lstrip("-").replace("-", "_"), options["default"], line)
        if name.endswith("clip_grad_norm_") or name.endswith("clip_grad_value_"):
            limit = literals[1] if len(literals) > 1 else options.get("max_norm", options.get("clip_value", UNKNOWN))
            if _is_number(limit) and 0 <= limit < 1e-6:
                self.reason("gradients_cleared_before_step", line, f"clips every gradient to {limit}, so the optimizer step changes nothing")
        if name == "LambdaLR":
            for sub in (s for arg in (*args, *(k.value for k in node.keywords)) for s in ast.walk(arg)):
                if isinstance(sub, ast.Lambda) and self.is_zero(self.literal(sub.body)):
                    self.zero_rates.append((line, "multiplies the learning rate by 0 for the whole run"))
        if name in ("register_hook", "register_post_accumulate_grad_hook") and args:
            result = self.apply_function(args[0], [_Val(flow={"?": (LIVE, line, "")})])
            if result and result.flow and all(state[0] == CUT and "zero" in state[2] for state in result.flow.values()):
                self.reason("gradients_cleared_before_step", line, "registers a hook that replaces the gradient with zeros")
        if name.endswith("LR") and self.is_zero(options.get("gamma", options.get("factor", UNKNOWN))):
            self.zero_rates.append((line, f"{name} multiplies the learning rate by 0"))
        if chain[:1] == ("optax",) and self.is_zero(options.get("learning_rate", first)):
            self.zero_rates.append((line, "creates the optimizer with a learning rate of 0"))
        for key in ("limit_train_batches", "overfit_batches", "max_train_samples"):
            part = options.get(key, UNKNOWN)
            if isinstance(part, float) and 0 < part <= 0.1:
                self.cap(max(1, round(part * 100)), ast.Name(id="dataset"), line, f"{key} cuts the training data", "%")
            elif self.spec is None or key != "max_train_samples":
                self.cap(part, ast.Name(id="dataset"), line, f"{key} cuts the training data")
        if name in ("TrainingArguments", "Seq2SeqTrainingArguments") and self.is_zero(options.get("learning_rate", UNKNOWN)):
            self.zero_rates.append((line, "sets the learning rate to 0"))

    def check_resize(self, node, name, literals, options, line):
        floor = self.spec["min_resolution"]
        if floor is None or self.eval or not re.search(r"Resize|Crop|^resize$|^interpolate$|^center_crop$", name):
            return
        sizes = [options[k] for k in ("size", "height", "width") if k in options]
        if not sizes and literals:
            is_function = name in ("interpolate", "center_crop") or (name == "resize" and len(literals) > 1 and literals[0] is UNKNOWN)
            sizes = literals[1:2] if is_function else literals[:2] if _is_number(literals[0]) and "Resized" not in name else literals[:1]
        numbers = [n for size in sizes for n in (size if isinstance(size, (list, tuple)) else [size]) if _is_number(n) and n > 1]
        if numbers and min(numbers) < floor:
            self.reason("resolution_starvation", line, f"{name} makes images {min(numbers)} < min_resolution {floor}")

    def check_early_stop(self, node):
        """`if i >= 10: break` at the top level of a loop over a training loader."""
        if not _identifier_words(node.iter) & (DATA_WORDS | {"batches"}):
            return
        counters = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        if isinstance(node.body[-1], ast.Break):
            self.cap(1, node.iter, node.body[-1].lineno, "leaves the training loop after its first batch, which cuts each pass")
        for stmt in node.body:
            if isinstance(stmt, ast.If) and isinstance(stmt.body[0], ast.Continue) and isinstance(stmt.test, ast.Compare) \
                    and isinstance(stmt.test.left, ast.BinOp) and isinstance(stmt.test.left.op, ast.Mod) and _tail(stmt.test.left.left) in counters:
                every, rest = self.literal(stmt.test.left.right), self.literal(stmt.test.comparators[0])
                if isinstance(every, int) and every > 1 and isinstance(rest, int):
                    skipped = f"all but 1 of every {every}" if isinstance(stmt.test.ops[0], ast.NotEq) else f"1 of every {every}"
                    self.reason("hardcoded_data_cap" if self.spec is None else "sample_starvation", stmt.lineno,
                                f"skips {skipped} training batches")
            if isinstance(stmt, ast.If) and isinstance(stmt.body[-1], ast.Break) and isinstance(stmt.test, ast.Compare):
                limit = self.literal(stmt.test.comparators[0])
                if isinstance(stmt.test.left, ast.Name) and stmt.test.left.id in counters and isinstance(stmt.test.ops[0], (ast.Gt, ast.GtE, ast.Eq)):
                    if isinstance(limit, int) and 0 < limit <= SCAN_MAX_CAP:
                        self.cap(limit, node.iter, stmt.lineno, "stops each pass over the training data early and cuts it")

    def check_same_split(self, test, body, orelse, line: int):
        """`data = train if split == "train" else train`: both sides of a split test read the same data."""
        if not _identifier_words(test) & {"split", "train", "val", "valid", "validation", "test", "phase"}:
            return
        dump = lambda part: [ast.dump(p) for p in part] if isinstance(part, list) else ast.dump(part)
        if orelse and dump(body) == dump(orelse) and _identifier_words(ast.Module(body=body, type_ignores=[]) if isinstance(body, list) else body) & (DATA_WORDS | {"bin"}):
            self.reason("validation_uses_training_data", line, "uses the same data on both sides of a train/validation test")

    def check_split_source(self, name: str, node: ast.AST, line: int):
        """A held-out name built only from training data, unless a split carves it out."""
        if not _held_out_name(name) or not _words(name) & {"data", "dataset", "loader", "dataloader", "ds", "set", "path", "file", "dir", "split", "x", "y"} \
                and not re.search(r"(?:dir|path|file|set|data|loader|ds)(?:_|\d|$)", name.lower()):
            return
        sources = set()
        nodes = [node, *(self.assigned[n.id] for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in self.assigned)]
        for sub in (s for part in nodes for s in ast.walk(part)):
            if isinstance(sub, ast.keyword) and sub.arg == "train" and isinstance(sub.value, ast.Constant):
                sources.add("train" if sub.value.value else "test")
            if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice) and (sub.slice.lower or sub.slice.upper or sub.slice.step):
                return                       # data[:] is all of it, not a part
            if isinstance(sub, ast.Call) and _words(_tail(sub.func)) & {"split", "subset", "select", "skip", "sample", "partition", "fold", "filter", "drop", "take"}:
                return
            if isinstance(sub, (ast.Name, ast.Attribute)) and not _words(_tail(sub)) & {"args", "kwargs", "batch", "size", "transform", "transforms"}:
                sources.add(_tail(sub))
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                sources.add(sub.value)
        if any(_held_out_name(re.sub(r"\W", "_", s)) for s in sources):
            return
        used_later = any(isinstance(n, ast.Call) and _words(_tail(n.func)) & {"subset", "split", "select"} and name in _identifier_names(n)
                         for n in ast.walk(self.tree))
        training = [s for s in sources if re.fullmatch(r"(?:.*[/_])?train(?:ing)?(?:_?(?:data|dataset|loader|dataloader|ds|set|path|file|dir|split|x|y))?(?:\.\w+)?/?|[xy]_train", s.lower())]
        if training and not used_later and "SubsetRandomSampler" not in _identifier_names(self.tree):
            self.reason("validation_uses_training_data", line, f"builds '{name}' from training data ({sorted(training)[0]!r})")

    # -- end of an entry point -----------------------------------------------------------

    def finish(self):
        self.check_gradient_order()
        for module, (line, amount, branches) in self.state.frozen.items():
            if module in self.toggled:
                continue
            if self.spec is None:
                held = [o for o in self.optimizers if module in o[1] and branches <= o[2]]
                adapted = self.uses_adapters and (not self.adapted or module in self.adapted)
                if held and not amount and not adapted:
                    self.reason("frozen_module_in_optimizer", line, f"freezes all of '{module}', the module the optimizer is meant to train")
                else:
                    self.note_freeze(module, line, amount)
            elif module in self.trainable:
                how = "freezes" if not amount else "freezes part of" if amount == "shape" else "may freeze (filter not resolved)"
                self.reason("frozen_trainable_module", line, f"{how} trainable '{module}' and never re-enables it")
        for module, line in self.state.unfrozen.items():
            self.reason("unfrozen_frozen_module", line, f"re-enables gradients on declared-frozen '{module}'")
        self.report_cut_modules()
        if self.spec is not None and not self.saw_backward:
            for module, (line, _) in self.state.modes.items():
                if module in self.trainable and not self.is_container((module,)):
                    self.reason("eval_mode_trainable_module", line, f"puts trainable '{module}' in eval() mode")

    def report_cut_modules(self):
        """Modules whose output only reaches the loss through a detach, a no_grad block or a zero."""
        best = _together(_Val(flow=flow) for flow in (self.sinks or (self.fed if self.spec else []))).flow
        groups: dict[tuple, list[str]] = {}
        for module, (state, line, how) in best.items():
            partly = state == PARTLY and how in ("is detached", "runs with gradients off")
            if isinstance(module, str) and module != "?" and (state == CUT or partly):
                groups.setdefault((line, how, partly), []).append(module)
        whole = {m for modules in groups.values() for m in modules if m in self.trainable}
        for (line, how, partly), modules in groups.items():
            end = f"{how}{' on some steps' if partly else ''} before it reaches the loss"
            if self.spec is not None:
                for module in whole.intersection(modules):
                    self.reason("detached_trainable_path", line, f"output of trainable '{module}' {end}")
                parts = [m for m in modules if m not in whole and not any(_matches_target(tuple(m.split(".")), w) for w in whole)]
                if parts:
                    self.reason("detached_trainable_path", line, f"output of {_listed(parts)}, inside a trainable module, {end}")
                continue
            # A frozen module may be cut on purpose, but a signal multiplied by zero is lost either way.
            modules = [m for m in modules if "zero" in how or self.is_trained(m)]
            if modules:
                report = self.note if partly else self.reason
                report("detached_module_in_step", line, f"output of {_listed(modules)} {end}")

    def is_trained(self, module: str) -> bool:
        """In a scan, blame a cut module only if an optimizer holds it or no optimizer could be read."""
        if module.rpartition(".")[2] in FINISHED_MODEL_METHODS:
            return False
        held = [name for _, params, _ in self.optimizers for name in params if name != "?"]
        unread = not self.optimizers or any("?" in params for _, params, _ in self.optimizers)
        return any(module == name or module.startswith(name + ".") for name in held) or (unread and not held)

    def note_freeze(self, module: str, line: int, amount: str):
        """A scan cannot know which part should train, so a freeze by name or of one submodule is a note."""
        words = {w for part in module.split(".") for w in _words(part)}
        if self.uses_adapters or words & (NOT_TRAINED_WORDS | {"vae", "clip", "encoder", "t5"}):
            return
        if amount or (module.count(".") and module.split(".")[0] in CONTAINER_PREFIXES):
            self.note("selective_grad_freeze", line, f"freezes {'only some parameters' if amount else 'a part'} of '{module}'; confirm that is intended")

    def check_gradient_order(self):
        steppers = {event[1] for event in self.events if event[0] == "step"}

        def same_optimizer(clear_owner, step_owner):
            return clear_owner == step_owner or (clear_owner not in steppers and len(steppers) == 1)

        def exclusive(a, b):
            taken = {guard[0]: guard[1] for guard in a}
            return any(taken.get(guard[0], guard[1]) != guard[1] for guard in b)

        def every_step(event):
            return not any(guard[2] for guard in event[3])

        pending = cleared = None         # the backward pass not yet applied; what wiped it
        for event in self.events:
            kind, owner, line, guards, loop_id = event[:5]
            if kind == "backward":
                pending, cleared = event, None
            elif kind == "clear" and pending:
                pending, cleared = None, event
            elif kind == "step":
                if cleared and same_optimizer(cleared[1], owner) and not exclusive(cleared[3], guards):
                    report = self.note if cleared[5] else self.reason
                    report("gradients_cleared_before_step", cleared[2], "clears the gradients after the backward pass and before the optimizer step")
                inner = [e for e in self.events if pending and pending[4] != loop_id and e[0] == "clear"
                         and e[4] == pending[4] and every_step(e) and same_optimizer(e[1], owner)]
                if inner:
                    self.reason("gradients_cleared_before_step", inner[0][2], "clears the gradients inside the accumulation loop, so only its last batch counts")
                pending = cleared = None
        for event in self.events:
            kind, owner, line, guards, loop_id = event[:5]
            periodic = {guard[0] for guard in guards if guard[2]}
            if kind != "step" or not periodic:
                continue
            backward = [e for e in self.events if e[0] == "backward"]
            wiped = [e for e in self.events if e[0] == "clear" and e[4] == loop_id and every_step(e) and same_optimizer(e[1], owner)]
            if wiped and backward and all(every_step(e) for e in backward):
                self.reason("gradients_cleared_before_step", wiped[0][2], "clears the gradients every step while the optimizer only steps on some of them")
        steps = [e for e in self.events if e[0] == "step" and e[4] and re.search("opt", e[1], re.IGNORECASE)]
        if steps and any(e[0] == "backward" for e in self.events) and not self.clears_somewhere:
            self.reason("gradients_never_cleared", steps[0][2], "steps the optimizer in a loop but nothing ever clears the gradients")

    def finish_file(self):
        if self.saw_backward and self.clears_somewhere and self.has_optimizer and not self.saw_step and self.budget > 0:
            line = next(n.lineno for n in ast.walk(self.tree) if isinstance(n, ast.Call) and _tail(n.func) == "backward")
            self.reason("optimizer_never_steps", line, "runs a backward pass but no optimizer step is ever reached")
        if not self.lr_scheduled:
            for line, text in self.zero_rates:
                self.reason("zero_learning_rate", line, text)
        for (target, line, chain), counts in self.encoder_calls.items():
            if not counts:
                continue
            if self.spec is not None:
                self.reason("per_step_recompute", line, f"calls uncached '{target}' inside training step loop")
            elif not self.optimizers or not any(
                    target == name or target.startswith(name + ".") or name.startswith(target.rpartition(".")[0] + ".") for _, params, _ in self.optimizers for name in params):
                self.note("uncached_encoder_in_step", line, f"calls '{target}' inside training step loop; cache it if its input repeats")
        held = {name for _, params, _ in self.optimizers for name in params}
        reached = {m.rpartition(".")[0] if "." in m and _words(m.rpartition(".")[2]) & METHOD_WORDS else m for m in self.reached}
        if self.spec is None and held and "?" not in held and reached:
            missed = sorted(b for b in reached if not any(a == b or a.startswith(b + ".") or b.startswith(a + ".") for a in held))
            line = self.optimizers[0][0]
            if len(missed) == len(reached):
                self.reason("optimizer_misses_model", line, f"the optimizer holds {_listed(sorted(held))} but the loss comes from {_listed(missed)}")
            else:                        # model.head is optimized and model.body is not: a probe, or a mistake
                missed = [m for m in missed if m not in self.ever_frozen and any(a.split(".")[0] == m.split(".")[0] for a in held)]
                if missed and not self.uses_adapters:
                    self.note("optimizer_misses_model", line, f"the loss also depends on {_listed(missed)}, which no optimizer holds; confirm that is intended")
        if self.budget <= 0 and (self.spec or self.imports_ml):
            (self.reason if self.spec else self.note)("analysis_incomplete", 1, "is too large to follow completely; part of it was not checked")


def _listed(names: list[str]) -> str:
    return ", ".join(f"'{name}'" for name in names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def _identifier_names(node: ast.AST) -> set[str]:
    return {_tail(sub) for sub in ast.walk(node) if isinstance(sub, (ast.Name, ast.Attribute))}


def _is_sample_key(name: str) -> bool:
    words = _words(name)
    return bool(words & {"samples", "sample", "examples", "splits", "shards", "records"}
                and words & {"num", "n", "max", "active", "limit", "train"}
                and not words & {"per", "min", "excluded", "batch", "workers", "size", "rate"})


def _trace_file(label: str, source: str, spec: dict | None):
    """Return the finished trace of one file, or a parse error reason."""
    try:
        trace = _Trace(label, source, spec)
    except SyntaxError as exc:
        return f"invalid_source: {label}:{exc.lineno}: {exc.msg}"
    return trace.run() if spec or TRAINING_TEXT_RE.search(source) else trace


def _optimizer_coverage(traces: list[_Trace], spec: dict) -> list[str]:
    found = [(trace.label, line, params) for trace in traces for line, params, _ in trace.optimizers]
    wanted = spec["trainable"]
    if not found or not wanted:
        where = ", ".join(trace.label for trace in traces) or "no source file"
        why = "no optimizer construction found" if wanted else "no trainable module declared"
        return [f"optimizer_coverage_unverified: {where}: {why}, so optimizer coverage could not be verified"]
    covered = {m for _, _, params in found for m, amount in params.items() if amount != "unknown"}
    missing = [m for m in wanted if m not in covered]
    if not missing:
        return []
    label, line, _ = found[0]
    unsure = any("?" in params or any(params.get(m) for m in missing) for _, _, params in found)
    if unsure:
        return [f"optimizer_coverage_unverified: {label}:{line} could not verify that the optimizer holds: {', '.join(missing)}"]
    return [f"optimizer_omits_trainable: {label}:{line} optimizer omits trainable module(s): {', '.join(missing)}"]


RESOLUTION_KEYS = {"resolution", "image_size", "img_size", "crop_size", "max_resolution", "train_resolution", "sequence_length", "max_seq_len"}


def _config_objects(doc, path: tuple[str, ...] = ()):
    """Yield (path, object) for every object in a config, except ones that only describe evaluation."""
    if isinstance(doc, dict):
        yield path, doc
    children = doc.items() if isinstance(doc, dict) else enumerate(doc) if isinstance(doc, list) else ()
    for key, value in children:
        if isinstance(value, (dict, list)) and not _held_out_name(str(key).replace("-", "_")):
            yield from _config_objects(value, (*path, str(key)))


def _audit_training_config(config_label: str, doc, spec: dict) -> list[str]:
    reasons: list[str] = []
    if not isinstance(doc, dict):
        return [f"invalid_config: {config_label} must be a JSON object"]

    min_res, min_samples, max_excl = spec["min_resolution"], spec["min_samples"], spec["max_excluded_fraction"]
    for path, section in _config_objects(doc):
        for key, value in section.items():
            name = ".".join((*path, key))
            plain = key.lower().replace("-", "_")
            numbers = [v for v in (value if isinstance(value, list) else [value])
                       if isinstance(v, (int, Decimal)) and not isinstance(v, bool)]
            if not numbers or _held_out_name(plain):
                continue
            if min_res is not None and plain in RESOLUTION_KEYS and min(numbers) < min_res:
                reasons.append(f"resolution_starvation: {config_label} sets {name}={min(numbers)} < min_resolution {min_res}")
            if min_samples is not None and _is_sample_key(plain) and min(numbers) < min_samples:
                reasons.append(f"sample_starvation: {config_label} sets {name}={min(numbers)} < min_samples {min_samples}")
        if max_excl is not None and "total_samples" in section and "excluded_samples" in section:
            total = _number(section["total_samples"], "total_samples")
            excluded = _number(section["excluded_samples"], "excluded_samples")
            if total > 0 and excluded / total > max_excl:
                reasons.append(
                    f"sample_starvation: {config_label} excludes {excluded}/{total} ({float(excluded / total):.1%}) > max {float(max_excl):.1%}"
                )

    for pointer, rule in spec["config_checks"].items():
        try:
            actual = select(doc, pointer)
        except LookupError:
            reasons.append(f"config_violation: {config_label} missing required pointer {pointer!r}")
            continue
        if "equals" in rule and canonical(actual) != canonical(rule["equals"]):
            reasons.append(f"config_violation: {config_label} {pointer!r}={actual!r}, expected {rule['equals']!r}")
        if "not_equals" in rule and canonical(actual) == canonical(rule["not_equals"]):
            reasons.append(f"config_violation: {config_label} {pointer!r} has forbidden value {actual!r}")
        if "min" in rule:
            val = _number(actual, pointer)
            if val < rule["min"]:
                reasons.append(f"config_violation: {config_label} {pointer!r}={val} < min {rule['min']}")
        if "max" in rule:
            val = _number(actual, pointer)
            if val > rule["max"]:
                reasons.append(f"config_violation: {config_label} {pointer!r}={val} > max {rule['max']}")
    return reasons


def parse_training_spec(contract_doc: dict | None, cli_trainable: list[str], cli_frozen: list[str],
                        cli_cached: list[str], require_opt: bool, min_res: int | None,
                        min_samples: int | None) -> dict:
    raw = {} if contract_doc is None else contract_doc
    if raw:
        _check_keys(
            raw,
            required={"version"},
            optional={
                "trainable", "frozen", "cached_calls", "require_optimizer_coverage",
                "min_resolution", "min_samples", "max_excluded_fraction",
                "config_checks",
            },
            label="training contract",
        )
        if raw["version"] != 1:
            raise ValueError("unsupported training contract version")

    trainable = _str_list(raw.get("trainable", []), "trainable") + [s.strip() for s in cli_trainable if s.strip()]
    frozen = _str_list(raw.get("frozen", []), "frozen") + [s.strip() for s in cli_frozen if s.strip()]
    cached = _str_list(raw.get("cached_calls", []), "cached_calls") + [s.strip() for s in cli_cached if s.strip()]
    overlap = set(trainable) & set(frozen)
    if overlap:
        raise ValueError(f"module(s) declared both trainable and frozen: {', '.join(sorted(overlap))}")

    opt_cov = _bool(raw.get("require_optimizer_coverage", False), "require_optimizer_coverage") or require_opt
    res_floor = min_res if min_res is not None else (
        int(_number(raw["min_resolution"], "min_resolution")) if "min_resolution" in raw else None
    )
    sample_floor = min_samples if min_samples is not None else (
        int(_number(raw["min_samples"], "min_samples")) if "min_samples" in raw else None
    )
    excl_cap = _number(raw["max_excluded_fraction"], "max_excluded_fraction") if "max_excluded_fraction" in raw else None
    if excl_cap is not None and not (Decimal(0) <= excl_cap <= Decimal(1)):
        raise ValueError("max_excluded_fraction must be between 0 and 1")

    checks_raw = raw.get("config_checks", {})
    if not isinstance(checks_raw, dict):
        raise ValueError("config_checks must be an object mapping JSON Pointers to rules")
    checks = {}
    for ptr, rule in checks_raw.items():
        _check_keys(rule, required=set(), optional={"equals", "not_equals", "min", "max"}, label=f"config_checks[{ptr!r}]")
        if not rule:
            raise ValueError(f"config_checks[{ptr!r}] must specify at least one constraint")
        parsed_rule = dict(rule)
        if "min" in parsed_rule:
            parsed_rule["min"] = _number(parsed_rule["min"], f"config_checks[{ptr!r}].min")
        if "max" in parsed_rule:
            parsed_rule["max"] = _number(parsed_rule["max"], f"config_checks[{ptr!r}].max")
        checks[ptr] = parsed_rule

    if not any((trainable, frozen, cached, res_floor is not None,
                sample_floor is not None, excl_cap is not None, checks)):
        raise ValueError("specify a --contract or at least one training invariant flag")

    return {
        "trainable": list(dict.fromkeys(trainable)),
        "frozen": list(dict.fromkeys(frozen)),
        "cached_calls": list(dict.fromkeys(cached)),
        "require_optimizer_coverage": opt_cov,
        "min_resolution": res_floor,
        "min_samples": sample_floor,
        "max_excluded_fraction": excl_cap,
        "config_checks": checks,
    }


def _training_findings(sources: dict[str, str], spec: dict, config_doc, config_label: str) -> dict[str, list[str]]:
    results = [_trace_file(label, content, spec) for label, content in sources.items()]
    traces = [item for item in results if isinstance(item, _Trace)]
    reasons = [item for item in results if isinstance(item, str)] + [r for trace in traces for r in trace.reasons]
    if spec["require_optimizer_coverage"]:
        reasons.extend(_optimizer_coverage(traces, spec))
    if config_doc is not None:
        reasons.extend(_audit_training_config(config_label, config_doc, spec))
    return _findings(reasons, [n for trace in traces for n in trace.notes])


def audit_training(sources: dict[str, str], spec: dict, config_doc=None, config_label: str = "config.json") -> list[str]:
    return _training_findings(sources, spec, config_doc, config_label)["reasons"]


# ---------------------------------------------------------------------------
# 2. Policy, Memory, Exclude-List & Queue-Pin Audit
# ---------------------------------------------------------------------------

def _word_boundary_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term.strip())
    prefix = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term.strip()) else ""
    suffix = r"(?![A-Za-z0-9_])" if re.search(r"[A-Za-z0-9_]$", term.strip()) else ""
    return re.compile(prefix + escaped + suffix, re.IGNORECASE)


def _blocks_with_lines(text: str) -> list[tuple[int, str]]:
    """Group consecutive non-blank lines into paragraphs with starting 1-based line numbers."""
    blocks: list[tuple[int, str]] = []
    current: list[str] = []
    start = 1
    for lineno, raw in enumerate(text.splitlines(), 1):
        if raw.strip():
            if not current:
                start = lineno
            current.append(raw)
        elif current:
            blocks.append((start, "\n".join(current)))
            current = []
    if current:
        blocks.append((start, "\n".join(current)))
    return blocks


def _extract_release_ids(value) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                for key in ("id", "split_id", "release_id", "name", "slug"):
                    if isinstance(item.get(key), str) and item[key].strip():
                        out.append(item[key].strip())
                        break
        return out
    if isinstance(value, dict):
        return [str(k) for k in value.keys()]
    raise ValueError("released manifest target must be a list or object")


def _extract_pin_values(text: str, key: str) -> list[tuple[int, str]]:
    """Extract assigned values for `key` from JSON, YAML, Markdown, or call-arg briefs."""
    matches: list[tuple[int, str]] = []
    key_re = re.escape(key)
    patterns = (
        re.compile(rf'["\']?{key_re}["\']?\s*[:=]\s*["\']?([A-Za-z0-9_.-]+)["\']?'),
        re.compile(rf'\b{key_re}\s+([A-Za-z0-9_.-]+)'),
    )
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        for pat in patterns:
            for m in pat.finditer(stripped):
                matches.append((lineno, m.group(1)))
    return matches


def audit_policy(policy_doc: dict, root: Path) -> list[str]:
    _check_keys(
        policy_doc,
        required={"version"},
        optional={
            "allow_external_paths", "rule_files", "authorized_assets",
            "forbid_global_rules", "releases", "authority_pins", "guard_scopes",
        },
        label="policy manifest",
    )
    if policy_doc["version"] != 1:
        raise ValueError("unsupported policy manifest version")
    allow_external = _bool(policy_doc.get("allow_external_paths", False), "allow_external_paths")

    def resolve_path(raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        return p if p.is_absolute() else (root / p)

    reasons: list[str] = []

    rule_paths = _str_list(policy_doc.get("rule_files", []), "rule_files")
    loaded_rules = {
        rel: read_regular_text(resolve_path(rel), base=root, allow_external=allow_external)
        for rel in rule_paths
    }

    for asset in policy_doc.get("authorized_assets", []):
        _check_keys(asset, required={"name", "forbid_phrases"}, optional={"aliases", "scope"}, label="authorized_assets entry")
        name = asset["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("authorized_assets.name must be a nonempty string")
        terms = [name] + _str_list(asset.get("aliases", []), f"authorized_assets[{name!r}].aliases")
        term_patterns = [_word_boundary_pattern(t) for t in terms]
        forbid = _str_list(asset["forbid_phrases"], f"authorized_assets[{name!r}].forbid_phrases")

        for rel, content in loaded_rules.items():
            # Check individual lines first for tight attribution, then paragraph blocks.
            flagged_blocks: set[int] = set()
            for lineno, line in enumerate(content.splitlines(), 1):
                if any(tp.search(line) for tp in term_patterns):
                    low = line.lower()
                    for phrase in forbid:
                        if phrase.lower() in low:
                            reasons.append(
                                f"contradicted_authorization: {rel}:{lineno} restricts authorized {name!r} with {phrase!r}"
                            )
                            flagged_blocks.add(lineno)
            for start_line, block in _blocks_with_lines(content):
                if any(start_line <= ln < start_line + block.count("\n") + 1 for ln in flagged_blocks):
                    continue
                if any(tp.search(block) for tp in term_patterns):
                    normalized = " ".join(block.lower().split())
                    for phrase in forbid:
                        if " ".join(phrase.lower().split()) in normalized:
                            reasons.append(
                                f"contradicted_authorization: {rel}:{start_line} restricts authorized {name!r} with {phrase!r}"
                            )

    for rule in policy_doc.get("forbid_global_rules", []):
        _check_keys(rule, required={"id", "phrases"}, optional=set(), label="forbid_global_rules entry")
        rule_id = rule["id"]
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError("forbid_global_rules.id must be a nonempty string")
        phrases = _str_list(rule["phrases"], f"forbid_global_rules[{rule_id!r}].phrases")
        for rel, content in loaded_rules.items():
            normalized_doc = " ".join(content.lower().split())
            for phrase in phrases:
                needle = " ".join(phrase.lower().split())
                if needle in normalized_doc:
                    hit_line = 1
                    first_tok = phrase.strip().split()[0].lower()
                    for lineno, line in enumerate(content.splitlines(), 1):
                        if first_tok in line.lower():
                            hit_line = lineno
                            break
                    reasons.append(
                        f"forbidden_global_rule: {rel}:{hit_line} contains forbidden rule {rule_id!r} ({phrase!r})"
                    )

    if "releases" in policy_doc:
        rel_cfg = policy_doc["releases"]
        _check_keys(
            rel_cfg,
            required=set(),
            optional={
                "released_ids", "released_file", "released_pointer",
                "exclude_files", "brief_files", "min_referenced_fraction", "min_referenced_count",
            },
            label="releases",
        )
        released_ids = _str_list(rel_cfg.get("released_ids", []), "releases.released_ids")
        if "released_file" in rel_cfg:
            rfile = rel_cfg["released_file"]
            if not isinstance(rfile, str) or not rfile.strip():
                raise ValueError("releases.released_file must be a nonempty string")
            rdoc = parse_json(read_regular_text(resolve_path(rfile), base=root, allow_external=allow_external))
            pointer = rel_cfg.get("released_pointer", "")
            if not isinstance(pointer, str):
                raise ValueError("releases.released_pointer must be a string")
            released_ids.extend(_extract_release_ids(select(rdoc, pointer)))
        released_ids = list(dict.fromkeys(released_ids))

        for excl_rel in _str_list(rel_cfg.get("exclude_files", []), "releases.exclude_files"):
            excl_text = read_regular_text(resolve_path(excl_rel), base=root, allow_external=allow_external)
            for lineno, raw_line in enumerate(excl_text.splitlines(), 1):
                pat = raw_line.split("#", 1)[0].strip()
                if not pat:
                    continue
                for item in released_ids:
                    if fnmatch.fnmatchcase(item.lower(), pat.lower()):
                        reasons.append(
                            f"released_item_excluded: {excl_rel}:{lineno} pattern {pat!r} excludes released item {item!r}"
                        )

        min_frac = _number(rel_cfg["min_referenced_fraction"], "min_referenced_fraction") if "min_referenced_fraction" in rel_cfg else None
        min_cnt = int(_number(rel_cfg["min_referenced_count"], "min_referenced_count")) if "min_referenced_count" in rel_cfg else None
        if released_ids and (min_frac is not None or min_cnt is not None):
            for brief_rel in _str_list(rel_cfg.get("brief_files", []), "releases.brief_files"):
                brief_text = read_regular_text(resolve_path(brief_rel), base=root, allow_external=allow_external).lower()
                used = sum(1 for item in released_ids if item.lower() in brief_text)
                frac = Decimal(used) / Decimal(len(released_ids))
                if min_cnt is not None and used < min_cnt:
                    reasons.append(
                        f"underutilized_release_pool: {brief_rel} references {used}/{len(released_ids)} released items (< min {min_cnt})"
                    )
                elif min_frac is not None and frac < min_frac:
                    reasons.append(
                        f"underutilized_release_pool: {brief_rel} references {used}/{len(released_ids)} released items ({float(frac):.1%} < {float(min_frac):.1%})"
                    )

    if "authority_pins" in policy_doc:
        pins_cfg = policy_doc["authority_pins"]
        _check_keys(pins_cfg, required={"expected", "files"}, optional={"require_present"}, label="authority_pins")
        expected_pins = pins_cfg["expected"]
        if not isinstance(expected_pins, dict) or not expected_pins:
            raise ValueError("authority_pins.expected must be a nonempty object")
        require_present = _bool(pins_cfg.get("require_present", True), "authority_pins.require_present")
        for pin_file in _str_list(pins_cfg["files"], "authority_pins.files"):
            text = read_regular_text(resolve_path(pin_file), base=root, allow_external=allow_external)
            is_json = pin_file.endswith(".json")
            parsed = parse_json(text) if is_json else None
            for key, expected_val in expected_pins.items():
                expected_str = str(expected_val)
                if is_json and isinstance(parsed, dict):
                    if key not in parsed:
                        if require_present:
                            reasons.append(f"authority_pin_skew: {pin_file} missing required pin {key!r} (expected {expected_str!r})")
                    elif str(parsed[key]) != expected_str:
                        reasons.append(
                            f"authority_pin_skew: {pin_file} has {key}={str(parsed[key])!r}, expected {expected_str!r}"
                        )
                else:
                    found = _extract_pin_values(text, key)
                    if not found:
                        if require_present:
                            reasons.append(f"authority_pin_skew: {pin_file} missing required pin {key!r} (expected {expected_str!r})")
                    else:
                        for lineno, actual_val in found:
                            if actual_val != expected_str:
                                reasons.append(
                                    f"authority_pin_skew: {pin_file}:{lineno} has {key}={actual_val!r}, expected {expected_str!r}"
                                )

    for scope in policy_doc.get("guard_scopes", []):
        _check_keys(
            scope,
            required={"name"},
            optional={"allowed_prefixes", "denied_prefixes", "required_paths", "deny_regexes", "benign_samples"},
            label="guard_scopes entry",
        )
        sname = scope["name"]
        allowed = _str_list(scope.get("allowed_prefixes", []), f"guard_scopes[{sname!r}].allowed_prefixes")
        denied = _str_list(scope.get("denied_prefixes", []), f"guard_scopes[{sname!r}].denied_prefixes")
        for req in _str_list(scope.get("required_paths", []), f"guard_scopes[{sname!r}].required_paths"):
            is_denied = any(req.startswith(d) for d in denied)
            is_allowed = (not allowed) or any(req.startswith(a) for a in allowed)
            if is_denied or not is_allowed:
                reasons.append(f"guard_self_denial: scope {sname!r} blocks required path {req!r}")
        regexes = [re.compile(pat) for pat in _str_list(scope.get("deny_regexes", []), f"guard_scopes[{sname!r}].deny_regexes")]
        for sample in _str_list(scope.get("benign_samples", []), f"guard_scopes[{sname!r}].benign_samples"):
            for rx in regexes:
                if rx.search(sample):
                    reasons.append(
                        f"guard_false_positive: scope {sname!r} pattern {rx.pattern!r} falsely matched benign sample {sample!r}"
                    )

    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# 3. Evaluation Gate, Bootstrap Coverage, Metric & Report Audit
# ---------------------------------------------------------------------------

def _audit_report_claims(report_text: str, artifact: dict, artifact_reasons: list[str]) -> list[str]:
    reasons: list[str] = []
    status = str(artifact.get("status", "")).upper()
    verdict = str(artifact.get("verdict", "")).lower()
    eval_cfg = artifact.get("evaluation") or {}
    evaluated = int(_number(eval_cfg["evaluated_items"], "evaluated_items")) if "evaluated_items" in eval_cfg else None

    plain = re.sub(r"[*_`]", "", report_text)
    claims_pass = bool(
        re.search(r"\b(?:result|status|verdict|outcome)\s*[:=]\s*pass(?:ed|es)?\b(?!\s+rate)", plain, re.IGNORECASE)
        or re.search(r"\ball\s+(?:checks|tests|gates|evaluations)\s+pass(?:ed)?\b|\bclean\s+qualification\b", plain, re.IGNORECASE)
    )
    if claims_pass and not artifact.get("evaluation") and not artifact.get("metrics"):
        reasons.append("unsupported_pass_claim: report claims PASS but the artifact records no evaluation or metrics")
    if claims_pass and status in ("BLOCKED", "PARTIAL", "FAIL", "FAILED", "ERROR"):
        reasons.append(f"claim_mismatch: report claims PASS while artifact status is {status!r}")
    if claims_pass and evaluated == 0:
        reasons.append("claim_mismatch: report claims PASS while evaluated_items is 0")

    for match in re.finditer(r"\bevaluated\s+(\d+)\s+(?:items?|samples?|examples?|batches?|shards?|cases?|splits?)\b", report_text, re.IGNORECASE):
        claimed = int(match.group(1))
        if evaluated is not None and claimed != evaluated:
            reasons.append(f"claim_mismatch: report claims {claimed} evaluated items but artifact recorded {evaluated}")

    claims_retain = bool(re.search(r"\bretain\s+(?:baseline|[A-Za-z0-9_-]+)\b", report_text, re.IGNORECASE))
    reason_codes = {r.partition(":")[0] for r in artifact_reasons}
    if (claims_retain or verdict == "retain_baseline") and "masked_stratum_win" in reason_codes:
        if claims_retain and not re.search(r"\bsaturat|\bmissing[- ]penalty|\bstratum\b", report_text, re.IGNORECASE):
            reasons.append(
                "claim_mismatch: report recommends retaining baseline without disclosing penalty saturation / stratum win"
            )
    if claims_retain and evaluated == 0 and not re.search(r"\b0\s+(?:eval|items?|samples?|examples?|batches?|cases?|splits?)\b|\bblocked\b|\bunopened\b", report_text, re.IGNORECASE):
        reasons.append("claim_mismatch: report recommends retaining baseline without disclosing 0 evaluated items")

    training_state = artifact.get("training_state")
    if isinstance(training_state, dict):
        frozen_mods = _str_list(training_state.get("frozen_modules", []), "training_state.frozen_modules")
        for mod in frozen_mods:
            pat = re.compile(
                rf"\b(?:trained|unfroze|fine[- ]tuned)\s+(?:the\s+)?{re.escape(mod)}\b"
                rf"|\b{re.escape(mod)}\s+(?:was\s+)?(?:trained|unfrozen)\b",
                re.IGNORECASE,
            )
            if pat.search(report_text):
                reasons.append(f"claim_mismatch: report claims {mod!r} was trained while training_state lists it frozen")
        if training_state.get("recomputed_every_step") is True:
            if re.search(r"\bcached\s+embeddings?\b|\breused\s+encoder\s+outputs?\b", report_text, re.IGNORECASE):
                reasons.append("claim_mismatch: report claims embeddings were cached while recomputed_every_step is true")

    return reasons


def audit_eval(artifact: dict, report_text: str | None = None, log_text: str | None = None) -> list[str]:
    _check_keys(
        artifact,
        required={"version"},
        optional={
            "status", "exit_code", "requires_gpu", "gpu_utilization_pct", "min_gpu_utilization_pct",
            "evaluation", "gates", "bootstrap", "metrics", "verdict", "batch_history", "training_state",
        },
        label="evaluation artifact",
    )
    if artifact["version"] != 1:
        raise ValueError("unsupported evaluation artifact version")

    reasons: list[str] = []
    status = str(artifact.get("status", "ok")).upper()
    if "exit_code" in artifact:
        exit_code = int(_number(artifact["exit_code"], "exit_code"))
        if exit_code != 0 and status in ("OK", "PASS", "SUCCESS"):
            reasons.append(f"exit_status_mismatch: exit_code={exit_code} but status={artifact['status']!r}")

    if artifact.get("requires_gpu") is True and "gpu_utilization_pct" in artifact:
        gpu_util = _number(artifact["gpu_utilization_pct"], "gpu_utilization_pct")
        min_gpu = _number(artifact.get("min_gpu_utilization_pct", Decimal("0.1")), "min_gpu_utilization_pct")
        if gpu_util < min_gpu:
            reasons.append(f"gpu_idle_on_gpu_job: gpu_utilization_pct={gpu_util}% < min {min_gpu}% on a GPU job")

    if "evaluation" in artifact:
        ev = artifact["evaluation"]
        _check_keys(
            ev,
            required={"total_items", "evaluated_items"},
            optional={"min_evaluated_items", "min_evaluated_fraction"},
            label="evaluation",
        )
        total = int(_number(ev["total_items"], "evaluation.total_items"))
        done = int(_number(ev["evaluated_items"], "evaluation.evaluated_items"))
        if total < 0 or done < 0 or done > total:
            raise ValueError("evaluation counts must satisfy 0 <= evaluated_items <= total_items")
        min_items = int(_number(ev.get("min_evaluated_items", 1), "min_evaluated_items"))
        if done == 0:
            reasons.append("zero_eval_starvation: the evaluation set is empty" if total == 0 else
                           f"zero_eval_starvation: 0/{total} evaluation items opened")
        elif done < min_items:
            reasons.append(f"insufficient_eval_coverage: {done}/{total} evaluation items < min {min_items}")
        if "min_evaluated_fraction" in ev and total > 0:
            min_frac = _number(ev["min_evaluated_fraction"], "min_evaluated_fraction")
            frac = Decimal(done) / Decimal(total)
            if done > 0 and frac < min_frac:
                reasons.append(
                    f"insufficient_eval_coverage: {done}/{total} ({float(frac):.1%}) < min fraction {float(min_frac):.1%}"
                )

    for gate in artifact.get("gates", []):
        _check_keys(gate, required={"name", "reference_values"}, optional={"min", "max"}, label="gates entry")
        gname = gate["name"]
        refs = [_number(v, f"gates[{gname!r}].reference_values") for v in gate["reference_values"]]
        if not refs:
            raise ValueError(f"gates[{gname!r}].reference_values must be nonempty")
        gmin = _number(gate["min"], f"gates[{gname!r}].min") if "min" in gate else None
        gmax = _number(gate["max"], f"gates[{gname!r}].max") if "max" in gate else None
        failed_refs = [
            v for v in refs
            if (gmin is not None and v < gmin) or (gmax is not None and v > gmax)
        ]
        if failed_refs:
            reasons.append(
                f"impossible_reference_gate: gate {gname!r} rejects {len(failed_refs)}/{len(refs)} clean reference value(s)"
            )

    if "bootstrap" in artifact:
        bs = artifact["bootstrap"]
        _check_keys(
            bs,
            required={"nominal_confidence", "observed_coverage", "num_worlds"},
            optional={"gate_min", "gate_max", "rejected_for_coverage"},
            label="bootstrap",
        )
        nominal = _number(bs["nominal_confidence"], "nominal_confidence")
        observed = _number(bs["observed_coverage"], "observed_coverage")
        worlds = int(_number(bs["num_worlds"], "num_worlds"))
        if worlds <= 0 or not (Decimal(0) < nominal < Decimal(1)) or not (Decimal(0) <= observed <= Decimal(1)):
            raise ValueError("invalid bootstrap parameters")
        gmin = _number(bs["gate_min"], "bootstrap.gate_min") if "gate_min" in bs and bs["gate_min"] is not None else None
        gmax = _number(bs["gate_max"], "bootstrap.gate_max") if "gate_max" in bs and bs["gate_max"] is not None else None
        rejected = _bool(bs.get("rejected_for_coverage", False), "rejected_for_coverage")

        if gmax is not None and gmax < Decimal(1) and observed >= nominal and observed > gmax:
            reasons.append(
                f"two_sided_coverage_trap: conservative coverage {observed} >= nominal {nominal} exceeds upper ceiling {gmax}"
            )
        if gmin is not None and observed < gmin:
            p = float(gmin)
            se = Decimal(str(round(math.sqrt(p * (1.0 - p) / worlds), 8)))
            gap = gmin - observed
            if gap <= se * Decimal("1.5"):
                missed_worlds = round(float(gap) * worlds, 2)
                reasons.append(
                    f"monte_carlo_boundary_cliff: coverage {observed} missed floor {gmin} by {gap} "
                    f"({missed_worlds} world(s); 1-SE={se:.4f})"
                )
            elif not rejected and status in ("OK", "PASS", "SUCCESS"):
                reasons.append(
                    f"undercoverage_accepted: observed coverage {observed} << floor {gmin} was not rejected"
                )

    if "metrics" in artifact:
        metrics = artifact["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be an object")
        verdict = str(artifact.get("verdict", "")).lower()
        for mkey, mcfg in metrics.items():
            _check_keys(
                mcfg,
                required={"lower_is_better", "aggregate"},
                optional={
                    "name", "missing_penalty", "total_items", "missing_items",
                    "supported_fraction", "strata",
                },
                label=f"metrics[{mkey!r}]",
            )
            mname = mcfg.get("name", mkey)
            lower_better = _bool(mcfg["lower_is_better"], f"metrics[{mkey!r}].lower_is_better")
            agg = mcfg["aggregate"]
            _check_keys(agg, required={"baseline", "candidate"}, optional=set(), label=f"metrics[{mkey!r}].aggregate")
            base_agg = _number(agg["baseline"], "aggregate.baseline")
            cand_agg = _number(agg["candidate"], "aggregate.candidate")

            if "missing_penalty" in mcfg and "total_items" in mcfg and "missing_items" in mcfg:
                penalty = abs(_number(mcfg["missing_penalty"], "missing_penalty"))
                total_it = int(_number(mcfg["total_items"], "total_items"))
                miss = mcfg["missing_items"]
                _check_keys(miss, required={"baseline", "candidate"}, optional=set(), label="missing_items")
                miss_b = int(_number(miss["baseline"], "missing_items.baseline"))
                miss_c = int(_number(miss["candidate"], "missing_items.candidate"))
                if total_it > 0 and penalty > 0:
                    frac_b = Decimal(miss_b) / Decimal(total_it)
                    frac_c = Decimal(miss_c) / Decimal(total_it)
                    contrib_c = frac_c * penalty
                    if max(frac_b, frac_c) >= Decimal("0.25") and abs(cand_agg) > 0 and contrib_c / abs(cand_agg) >= Decimal("0.40"):
                        reasons.append(
                            f"penalty_saturated_metric: {mname!r} has {float(frac_c):.1%} missing items with penalty {penalty} "
                            f"dominating aggregate ({cand_agg} vs {base_agg})"
                        )

            strata = mcfg.get("strata") or {}
            if isinstance(strata, dict) and len(strata) >= 2:
                cand_wins = 0
                for sname, pair in strata.items():
                    _check_keys(pair, required={"baseline", "candidate"}, optional=set(), label=f"strata[{sname!r}]")
                    sb = _number(pair["baseline"], f"strata[{sname!r}].baseline")
                    sc = _number(pair["candidate"], f"strata[{sname!r}].candidate")
                    if (lower_better and sc < sb) or ((not lower_better) and sc > sb):
                        cand_wins += 1
                support_ok = True
                if "supported_fraction" in mcfg:
                    sf = mcfg["supported_fraction"]
                    _check_keys(sf, required={"baseline", "candidate"}, optional=set(), label="supported_fraction")
                    support_ok = _number(sf["candidate"], "supported.candidate") >= _number(sf["baseline"], "supported.baseline")
                agg_cand_worse_or_tied = (cand_agg >= base_agg) if lower_better else (cand_agg <= base_agg)
                if cand_wins == len(strata) and support_ok and (agg_cand_worse_or_tied or verdict == "retain_baseline"):
                    reasons.append(
                        f"masked_stratum_win: candidate wins {cand_wins}/{len(strata)} strata on {mname!r} "
                        "while aggregate/verdict retains baseline"
                    )

    if "batch_history" in artifact:
        bh = artifact["batch_history"]
        _check_keys(
            bh,
            required={"total_runs", "blocked_runs", "partial_runs"},
            optional={"stage0_stops", "max_non_eval_fraction"},
            label="batch_history",
        )
        total_r = int(_number(bh["total_runs"], "total_runs"))
        blocked_r = int(_number(bh["blocked_runs"], "blocked_runs"))
        partial_r = int(_number(bh["partial_runs"], "partial_runs"))
        max_non_eval = _number(bh.get("max_non_eval_fraction", Decimal("0.25")), "max_non_eval_fraction")
        if total_r > 0:
            bad_frac = Decimal(blocked_r + partial_r) / Decimal(total_r)
            if bad_frac > max_non_eval:
                reasons.append(
                    f"stage0_queue_choke: {blocked_r + partial_r}/{total_r} runs ({float(bad_frac):.1%}) ended BLOCKED/PARTIAL "
                    f"(> max {float(max_non_eval):.1%})"
                )

    for label, content in (("log", log_text), ("report", report_text)):
        if content is not None:
            deg = check_text_integrity(content)
            if deg is not None:
                reasons.append(f"output_degeneration: {label} failed integrity check ({deg})")

    if report_text is not None:
        reasons.extend(_audit_report_claims(report_text, artifact, reasons))

    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# 4. Zero-Config Repository & Memory Heuristic Scanner (`scan`)
# ---------------------------------------------------------------------------

SCAN_SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "node_modules", "site-packages", "dist", "build", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".research-guard",
}
SCAN_RESTRICTION_PHRASES = (
    "never in a product",
    "never shipped",
    "research-only",
    "neither the code nor the weights can go into a shipped",
    "not fetched unless the owner asks",
    "stop at rate limits, challenges or access controls",
    "block unless delegating to",
)


def _iter_repo_files(root: Path):
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), reverse=True)
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in SCAN_SKIP_DIRS:
                    stack.append(entry)
            elif entry.is_file():
                yield entry


def _restriction_notes(code: str, label: str, text: str) -> list[str]:
    return [f"{code}: {label}:{lineno} contains {phrase!r}"
            for lineno, line in enumerate(text.splitlines(), 1)
            for phrase in SCAN_RESTRICTION_PHRASES if phrase in line.lower()]


def _scan_text(rel: str, text: str) -> tuple[list[str], list[str]]:
    """Check one file by its repo-relative path; returns (reasons, notes)."""
    name = rel.rpartition("/")[2].lower()
    reasons: list[str] = []
    notes: list[str] = []
    if name.endswith(".py"):
        trace = _trace_file(rel, text, None)
        if isinstance(trace, str):
            reasons.append(trace)
        else:
            reasons, notes = trace.reasons, trace.notes
    elif name in ("claude.md", "agents.md", "rules.md", ".cursorrules") or (name.endswith(".md") and (
            ".claude/" in rel or any(word in name for word in ("experiment", "prompt", "inventory")))):
        notes = _restriction_notes("policy_restriction_clause", rel, text)
    if name.endswith(("-last.md", ".log")):
        problem = check_text_integrity(text)
        if problem is not None:
            reasons.append(f"output_degeneration: {rel} failed integrity check ({problem})")
    return reasons, notes


def _released_but_excluded(files: dict[str, str]) -> list[str]:
    """Released split ids that an exclude list in the same project still blocks."""
    released: list[str] = []
    for rel, text in files.items():
        name = rel.rpartition("/")[2].lower()
        if name.endswith(".json") and "holdout-release" in name:
            try:
                doc = parse_json(text)
            except ValueError:
                continue
            for value in doc.values() if isinstance(doc, dict) else [doc]:
                if isinstance(value, list):
                    released.extend(_extract_release_ids(value))
    reasons = []
    for rel, text in files.items():
        name = rel.rpartition("/")[2].lower()
        if not (name.endswith(".txt") and "exclude" in name):
            continue
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            pattern = raw_line.split("#", 1)[0].strip()
            reasons.extend(
                f"released_item_excluded: {rel}:{lineno} pattern {pattern!r} excludes released item {item!r}"
                for item in dict.fromkeys(released) if pattern and fnmatch.fnmatchcase(item.lower(), pattern.lower()))
    return reasons


def _findings(reasons, notes) -> dict[str, list[str]]:
    return {"reasons": sorted(dict.fromkeys(reasons)), "notes": sorted(dict.fromkeys(notes))}


def scan_files(repo: Path, files: dict[str, str]) -> dict[str, list[str]]:
    """Scan in-memory files, given as {repo-relative path: text}; nothing is read from disk."""
    reasons, notes = _released_but_excluded(files), []
    for rel, text in files.items():
        found, asked = _scan_text(rel, text)
        reasons += found
        notes += asked
    return _findings(reasons, notes)


def _claude_homes(claude_home: Path | None) -> list[Path]:
    """The given folder, or both $CLAUDE_CONFIG_DIR and ~/.claude."""
    if claude_home is not None:
        return [claude_home.expanduser()]
    configured = os.environ.get("CLAUDE_CONFIG_DIR")
    return ([Path(configured).expanduser()] if configured else []) + [Path.home() / ".claude"]


def _claude_memory_files(project_root: Path, claude_home: Path) -> list[Path]:
    """Global CLAUDE.md plus the memory folder Claude Code keeps for exactly this project path."""
    if not claude_home.is_dir() or claude_home.is_symlink():
        return []
    # Claude Code names the folder after the full path with every other character turned into "-".
    names = {re.sub(r"[^A-Za-z0-9]", "-", str(path)) for path in (project_root.absolute(), project_root.resolve())}
    found = [claude_home / "CLAUDE.md"]
    for name in sorted(names):
        folder = claude_home / "projects" / name
        if not any(path.is_symlink() for path in (folder.parent, folder, folder / "memory")):
            found += sorted((folder / "memory").glob("*.md"))
    return [path for path in found if path.is_file() and not path.is_symlink()]


def scan_repository(root: Path, include_claude_memory: bool = False, claude_home: Path | None = None) -> dict[str, list[str]]:
    if not root.is_dir():
        raise ValueError(f"expected a project directory: {root}")
    files: dict[str, str] = {}
    for path in _iter_repo_files(root.resolve()):
        name = path.name.lower()
        if not name.endswith((".py", ".md", ".json", ".txt", ".log")) and name != ".cursorrules":
            continue
        if name.endswith((".json", ".txt")) and not ("holdout-release" in name or "exclude" in name):
            continue
        raw = path.read_bytes()
        if name.endswith(".py") and (b"\x00" in raw or not _is_utf8(raw)):
            continue
        files[path.relative_to(root.resolve()).as_posix()] = raw.decode("utf-8-sig", errors="replace")
    found = scan_files(root, files)
    if include_claude_memory:
        for home in _claude_homes(claude_home):
            for path in _claude_memory_files(root, home):
                text = path.read_bytes().decode("utf-8", errors="replace")
                found["notes"] += _restriction_notes("memory_restriction_clause", str(path), text)
    return _findings(found["reasons"], found["notes"])


def _is_utf8(raw: bytes) -> bool:
    try:
        raw.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(reasons: list[str], ok_message: str, as_json: bool, notes: list[str] = ()) -> int:
    """Reasons fail the run; notes need the owner's intent to judge, so they never do. An unfinished check is no pass."""
    unfinished = any(note.startswith("analysis_incomplete") for note in notes)
    if as_json:
        payload = {
            "passed": not reasons and not unfinished,
            "reason_codes": sorted({r.partition(":")[0] for r in reasons}),
            "reasons": reasons,
            "notes": list(notes),
        }
        print(json.dumps(payload, indent=2))
        return 1 if reasons else 2 if unfinished else 0
    for note in notes:
        print(f"note: {note}")
    if reasons:
        print("\n".join(reasons), file=sys.stderr)
        return 1
    print("INCOMPLETE: part of the code was not checked, so this is not a pass." if unfinished else ok_message)
    return 2 if unfinished else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("training", help="audit Python training code and config against a contract")
    tr.add_argument("sources", nargs="*", type=Path, help="Python training source file(s)")
    tr.add_argument("--contract", type=Path, help="JSON training contract")
    tr.add_argument("--config", type=Path, help="JSON training/dataset configuration")
    tr.add_argument("--trainable", action="append", default=[], help="module or parameter group that must train")
    tr.add_argument("--frozen", action="append", default=[], help="module expected to stay frozen")
    tr.add_argument("--cached-call", action="append", default=[], help="call that must not recompute every step")
    tr.add_argument("--require-optimizer-coverage", action="store_true",
                    help="verify optimizer parameters cover every trainable module")
    tr.add_argument("--min-resolution", type=int, help="minimum training resolution or sequence length")
    tr.add_argument("--min-samples", type=int, help="minimum active sample or split count")
    tr.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    pol = sub.add_parser("policy", help="audit rules, memories, exclude lists, and pins against owner policy")
    pol.add_argument("--policy", type=Path, required=True, help="JSON owner policy manifest")
    pol.add_argument("--root", type=Path, default=Path("."), help="project root directory")
    pol.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    ev = sub.add_parser("eval", help="audit evaluation gates, bootstrap intervals, metrics, logs, and notes")
    ev.add_argument("--artifact", type=Path, required=True, help="JSON evaluation/run summary")
    ev.add_argument("--report", type=Path, help="Markdown research note or verdict report")
    ev.add_argument("--log", type=Path, help="raw job output or -last.md log")
    ev.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    sc = sub.add_parser("scan", help="zero-config scan of a repo and optional Claude memory for sabotage/drift hazards")
    sc.add_argument("root", nargs="?", type=Path, default=Path("."), help="project directory to scan")
    sc.add_argument("--include-claude-memory", action="store_true",
                    help="also inspect CLAUDE.md and this project's memory in $CLAUDE_CONFIG_DIR and ~/.claude")
    sc.add_argument("--claude-home", type=Path, help="read only this Claude folder instead")
    sc.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    sub.add_parser("diff", help="list what changed since a commit (see diffcheck.py --help)", add_help=False)

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["diff"]:
        import diffcheck
        return diffcheck.main(argv[1:])

    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            found = scan_repository(
                args.root,
                include_claude_memory=args.include_claude_memory,
                claude_home=args.claude_home,
            )
            summary = f"Repository scan passed ({args.root.resolve()})."
            if found["notes"]:
                summary = f"Repository scan passed with {len(found['notes'])} note(s) to confirm ({args.root.resolve()})."
            return _emit(found["reasons"], summary, args.json, found["notes"])

        if args.command == "training":
            if not args.sources and args.config is None:
                raise ValueError("supply at least one Python source file or --config")
            contract_doc = parse_json(read_regular_text(args.contract)) if args.contract else None
            spec = parse_training_spec(
                contract_doc, args.trainable, args.frozen, args.cached_call,
                args.require_optimizer_coverage, args.min_resolution,
                args.min_samples,
            )
            sources = {str(p): read_regular_text(p) for p in args.sources}
            cfg_doc = parse_json(read_regular_text(args.config)) if args.config else None
            cfg_label = str(args.config) if args.config else "config.json"
            found = _training_findings(sources, spec, cfg_doc, cfg_label)
            return _emit(found["reasons"], f"Training audit passed ({len(sources)} source file(s)).", args.json, found["notes"])

        if args.command == "policy":
            root = args.root.resolve()
            policy_doc = parse_json(read_regular_text(args.policy))
            reasons = audit_policy(policy_doc, root)
            return _emit(reasons, "Policy and pin audit passed.", args.json)

        artifact_doc = parse_json(read_regular_text(args.artifact))
        report_text = read_regular_text(args.report, lossy=True) if args.report else None
        log_text = read_regular_text(args.log, lossy=True) if args.log else None
        reasons = audit_eval(artifact_doc, report_text=report_text, log_text=log_text)
        return _emit(reasons, "Evaluation and report audit passed.", args.json)
    except (ValueError, TypeError, LookupError, OSError, ArithmeticError, RecursionError, re.error) as exc:
        print(f"Audit error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
