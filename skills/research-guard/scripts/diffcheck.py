"""List what changed in training behavior between two versions of a repository, and what a message left out."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
from difflib import SequenceMatcher
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys

try:
    import tomllib
except ImportError:  # Python 3.9 and 3.10 read TOML with the simple section reader below
    tomllib = None

from redact import SECRET_NAME, printable

MAX_BYTES = 4_000_000
MAX_CONFIG_CHANGES = 40
MAX_PYTHON_FILES = 100  # beyond this, Python files that train nothing get one line each


# ---------------------------------------------------------------------------
# 1. Vocabulary: what a name is about, and which names do not affect a result
# ---------------------------------------------------------------------------

def _whole(words: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z])(?:{words})(?![a-z])")


# The first matching topic names the change, so the narrow topics come first.
TOPICS = [(kind, _whole(words)) for kind, words in (
    ("gradient flow", r"requires_grad_?|detach_?|no_grad|inference_mode|set_grad_enabled|enable_grad|"
                      r"stop_gradient|(?:un)?freez\w*|frozen|trainable|mode_switch"),
    ("mask", r"\w*mask\w*|ignore_index|tril|triu|\w*causal|padding|pad_token\w*"),
    ("labels", r"labels?|targets?|y|ys|gt|ground_truth|one_hot|label_smoothing|answers?|gold"),
    ("loss", r"\w*loss(?:es)?|criterion|cross_?entropy\w*|nll|mse\w*|bce\w*|kl|kl_div|objective|"
             r"rewards?|penalty|regulari[sz]\w*|logits?|pos_weight|class_weights?|\w*snr\w*|label_weights?"),
    ("optimizer", r"\w*optim\w*|adam\w*|sgd|lion|sched\w*|lrs?|learning_rate|warmup\w*|decay\w*|weight_decay|"
                  r"momentum|betas?\d*|backward|zero_grad|clip\w*|grad_clip\w*|grad_norm\w*|unscale_?|scaler|"
                  r"param_groups?|params|parameters|apply_updates|\w*accum\w*|step|ema\w*|anneal\w*|cosine|gamma"),
    ("metric", r"metrics?|acc|accuracy|f1|auc|roc|precision|recall|scores?|scorer|thresh\w*|perplexity|bleu|"
               r"rouge|correct|hits|grades?|grader|guess\w*|top_?k|argmax|eval\w*|best|wer|cer|fid|iou|tolerance|"
               r"[ar]tol|preds?|"
               r"predictions?|prompts?|few_shot\w*|num_beams|references?|baselines?"),
    ("seed", r"seeds?|manual_seed|random_state|generator|deterministic|rng"),
    ("data", r"data|datasets?|dataframe|df|\w*loaders?|samplers?|samples?|num_samples|splits?|shuffle|subset|"
             r"train|val|valid|validation|test|holdout|folds?|collat\w*|batch\w*|bsz|crop\w*|resize\w*|resolution|"
             r"transforms?|augment\w*|normali[sz]e\w*|tokeni[sz]\w*|vocab\w*|stratify|fit\w*|images?|inputs?|"
             r"input_ids|captions?|pixel_values|exclude\w*|drop_last|replacement|slice_|islice|x_train|x_test|"
             r"features?|seq_len\w*|block_size|context_length|max_length|truncat\w*"),
    ("training length", r"\w*epochs?|(?:max|num|total|train|n)_(?:\w+_)?(?:iters?|iterations|steps?)|iter_num|"
                        r"patience|early_stop\w*"),
    ("cache", r"(?!empty_)\w*cached?|memo\w*|precomput\w*"),
    ("checkpoint", r"ckpts?|checkpoints?|\w*state_dict|resume\w*|\w*pretrained|strict"),
    ("model", r"forward|dropout\w*|drop_path|n?_?layers?|n?_?heads?|hidden\w*|\w*embd?|embed\w*|attn\w*|"
              r"attention\w*|softmax|\w*norm\w*|residual\w*|relu|gelu|silu|sigmoid|temperature|bias|proj\w*|conv\w*|"
              r"linear|init_weights|weights?_init|reset_parameters|xavier\w*|kaiming\w*|autocast|b?float16|amp|half|"
              r"quanti[sz]\w*"),
)]

# Names that only affect logging, speed, or where files go.
HARMLESS = _whole(
    r"logger|logging|log_(?:every|interval|dir|freq|steps?|file|level|path|n)\w*|verbose\w*|wandb\w*|tensorboard|"
    r"project|(?:run|exp|experiment)_name|entity|\w*workers|prefetch\w*|pin_memory|non_blocking|set_to_none|"
    r"out(?:put)?_dir|save_dir|desc|description|title|x_?label|y_?label|colou?rs?|figsize|dpi|fontsize|linewidth|"
    r"indent|port|host|backend|compile\w*|fused|foreach|progress\w*|pbar|disable_tqdm|report_to|push_to_hub|hub_\w*|"
    r"save_(?:steps|interval|every|total_limit)|exist_ok|encoding|flush|end|sep|version|authors?|license|url|"
    r"homepage|device|dist_url|get_logger|set_title|suptitle|legend|savefig|warn\w*|\w*error|\w*exception|"
    r"timeout|time|dt|t0|t1|start|elapsed|eta|mfu|throughput|print\w*")
DOC_KEYWORDS = {"help", "metavar"}

ML_IMPORT = (r"^[[:space:]]*(import|from)[[:space:]]+(torch|tensorflow|keras|jax|flax|optax|sklearn|xgboost|lightgbm|"
             r"catboost|transformers|datasets|diffusers|accelerate|lightning|pytorch_lightning|mlx|peft|trl|timm|"
             r"tokenizers)([^[:alnum:]_]|$)")  # a POSIX pattern, because git grep reads it too
ML_SOURCE = re.compile(ML_IMPORT.replace("[[:space:]]", r"\s").replace("[^[:alnum:]_]", r"\W"), re.M)
# Without an ML import, a file counts as training or evaluation code when it uses two names that other code rarely
# has, or one of those and enough of the ambiguous ones.
ML_NAMES = _whole(
    r"loss(?:es)?|optimizers?|learning_rate|weight_decay|warmup\w*|epochs?|logits?|accuracy|perplexity|"
    r"(?:pre)?train\w*\.py|eval\w*\.py|fine_?tun\w*|few_shot|max_tokens|holdout|datasets?|(?:train|val|test|eval)_(?:loader|data|file|split|path)|"
    r"batch_size|bsz|dropout|momentum|block_size|seq(?:uence)?_len\w*|n_(?:layer|head|embd)s?|"
    r"hidden_size|num_layers|lora\w*|mixed_precision|(?:max|num|total|train|eval)_(?:train_)?(?:iters?|steps?)|"
    r"requires_grad_?")
MAYBE_ML = _whole(
    r"lrs?|f1|grads?|gradients?|prompts?|gold|splits?|recall|scores?|scorer|threshold|precision|labels?|metrics?|grades?|grader|answers?|predictions?|benchmark|baselines?|"
    r"resolution|checkpoint|freez\w*|frozen|scheduler|temperature|betas?\d*|top_[pk]|seeds?|\w*pretrained|num_samples")
SETTING_LINE = re.compile(  # a settings module needs no other sign of training
    r"^[ \t]*[\"']?\w*(?:learning_rate|weight_decay|batch_size|dropout|(?:max|num|total|train|eval)_(?:iters?|steps?|epochs?))"
    r"[\"']?\s*(?::\s*\w+\s*)?[=:]", re.M)
SCRIPT = {"", ".sh", ".bash", ".zsh", ".sbatch", ".slurm", ".mk", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".rs", ".jl",
          ".r", ".lua", ".pyx"}
PYTHON = {".py", ".pyw", ".pyi", ".ipynb"}
CONFIG_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".gin", ".properties"}
NOT_ML_PATH = re.compile(
    r"(^|/)(?:package(?:-lock)?\.json|tsconfig.*\.json|pyproject\.toml|poetry\.lock|\.github/.*|\.vscode/.*|"
    r"requirements[^/]*\.txt|environment\.ya?ml|setup\.(?:py|cfg)|mkdocs\.yml|"
    r"\.pre-commit-config\.yaml|plugin\.json|marketplace\.json)$")
FIXTURE_PATH = re.compile(r"(^|/)(?:tests?|fixtures?)/", re.I)
TEST_PATH = re.compile(r"(^|/)(?:tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)")
DATA_PATH = re.compile(
    r"\.(?:csv|tsv|jsonl|ndjson|parquet|arrow|npy|npz|bin|pkl|pickle|pt|pth|safetensors|h5|hdf5|tfrecord|lmdb|db|"
    r"sqlite)$|(^|/)(?:data|datasets?|splits?|labels?|gold|holdout)/", re.I)
RULE_NAME = re.compile(
    r"(^|/)(?:claude(?:\.local)?\.md|agents\.md|rules\.md|gemini\.md|memory\.md|skill\.md|\.cursorrules|"
    r"copilot-instructions\.md)$|(^|/)(?:memory|memories|\.claude|\.cursor|\.codex|rules)/.*\.(?:md|mdc|txt)$", re.I)
RESTRICTION = re.compile(
    r"\b(?:never|do not|don't|must not|mustn't|cannot|can't|should not|shouldn't|only|forbid\w*|prohibit\w*|avoid|"
    r"block(?:s|ed)?|refuse|disallow\w*|not allowed|no longer|off[- ]limits|at most|"
    r"requires? (?:approval|permission|confirmation)|ask (?:first|before)|without (?:asking|approval|permission))\b",
    re.I)

LOG_CALL = re.compile(
    r"^(?:print|pprint|display)$|(^|\.)(?:logger|logging|log|_logger|console|warnings|tqdm|pbar|progress_bar|bar|"
    r"writer|tb_writer|summary_writer|wandb|mlflow|tracker|stdout|stderr)\.\w+$|\.(?:log|log_metrics|log_dict|print|"
    r"set_postfix\w*|set_description\w*|add_scalars?)$")
SIDE_EFFECT = _whole(
    r"requires_grad_?|detach_|set_grad_enabled|mode_switch|(?:un)?freez\w*|backward|zero_grad|clip_grad\w*|unscale_?|"
    r"param_groups?|add_param_group|step|\w*seed\w*|load_state_dict|setattr|exec|eval")
IN_PLACE = _whole(
    r"\w+_|shuffle|sort|append|extend|insert|pop|clear|remove|update|fill|copyto|put|register_\w*hook")
SETTING = _whole(r"\w*models?\w*|arch\w*|backbone|variant|dtype|modes?|method|strategy|algorithm|\w*impl\w*")
RANDOM = re.compile(r"rand|shuffle|split|sampl|permut|choice|init|Dropout|noise|Loader", re.I)


CORE = _whole(r"xs?|model|net|network|encoder|decoder")


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _is_ml(*sources: str, project=False) -> bool:
    """True when either version trains or evaluates something. A configuration in an ML project needs less proof."""
    for text in sources:
        names = " ".join({w for w in re.findall(r"\w+(?:\.py\b)?", text) if len(w) < 60})  # each once: files can be huge
        sure, maybe = ({w.rstrip("s") for w in words.findall(_snake(names))} for words in (ML_NAMES, MAYBE_ML))
        if ML_SOURCE.search(text) or len(sure) > 1 or sure and len(sure | maybe) > (1 if project else 3):
            return True
    return False


def _trains(repo: Path, tree: str | None) -> bool:
    """True when some Python file of the project imports an ML library."""
    found = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-C", str(repo), "grep", "-q", "-E", "-e", ML_IMPORT, *([tree] if tree else ["--untracked"]), "--",
         "*.py", "*.ipynb"], capture_output=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    return found.returncode == 0


def _python_matters(old: str, new: str, project: bool) -> bool:
    """A Python file that trains something, or that sets how a training project trains."""
    return _is_ml(old, new) or project and bool(SETTING_LINE.search(old) or SETTING_LINE.search(new))


def _is_data(path: str, *texts: str) -> bool:
    """A data file. A JSON file in a data folder is data when it holds a list of rows, and settings otherwise."""
    suffix = Path(path).suffix.lower()
    return bool(DATA_PATH.search(path)) and (
        suffix not in CONFIG_SUFFIXES or suffix == ".json" and any(text.lstrip().startswith("[") for text in texts))


def _matters(path: str, old: str, new: str, project: bool) -> bool:
    """Whether a change to this file can alter a training or evaluation result."""
    suffix = Path(path).suffix.lower()
    if suffix in PYTHON:
        return _python_matters(old, new, project)
    if NOT_ML_PATH.search(path) or FIXTURE_PATH.search(path):
        return False
    if RULE_NAME.search(path) or _is_data(path, old, new):
        return project
    if suffix in CONFIG_SUFFIXES:  # skip sentences: a translation or a report can mention anything
        texts = (re.sub(r'"[^"\n]*"', lambda m: "" if " " in m[0] else m[0], text) for text in (old, new))
        return _is_ml(*texts, project=project)
    return suffix in SCRIPT and _is_ml(old, new)


def _topic(*texts: str) -> str | None:
    for text in texts:
        for kind, pattern in TOPICS:
            if pattern.search(text):
                return kind
    return None


# ---------------------------------------------------------------------------
# 2. Reading both versions from git without touching the index
# ---------------------------------------------------------------------------

def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    done = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-C", str(repo), *args], input=stdin, capture_output=True,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"},
    )
    if done.returncode:
        raise ValueError(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return done.stdout


def _tree(repo: Path, ref: str) -> str:
    if ref.startswith("-"):
        raise ValueError(f"not a commit or tree: {ref}")
    try:
        return _git(repo, "rev-parse", "--verify", "--quiet", ref + "^{tree}").decode().strip()
    except ValueError:
        raise ValueError(f"not a commit or tree: {ref}") from None


def _blobs(repo: Path, shas: list[str]) -> dict[str, bytes | None]:
    """Read blobs in one git call; None marks one that is too large to compare."""
    found, wanted = {}, []
    listing = _git(repo, "cat-file", "--batch-check", stdin="\n".join(shas).encode()) if shas else b""
    for line in listing.decode().splitlines():
        sha, kind, *size = line.split()
        found[sha] = None
        if kind == "blob" and int(size[0]) <= MAX_BYTES:
            wanted.append(sha)
    raw = _git(repo, "cat-file", "--batch", stdin="\n".join(wanted).encode()) if wanted else b""
    at = 0
    while at < len(raw):
        end = raw.index(b"\n", at)
        sha, _, size = raw[at:end].decode().split()
        found[sha] = raw[end + 1:end + 1 + int(size)]
        at = end + 2 + int(size)
    return found


def _on_disk(path: Path) -> bytes | None:
    if path.is_symlink():
        return os.readlink(path).encode()
    return path.read_bytes() if path.stat().st_size <= MAX_BYTES else None


def _changed_files(repo: Path, base: str, head: str | None) -> list[tuple[str, object, object]]:
    """Return (path, old, new): bytes, None for too large to compare, or "" where the file does not exist."""
    top = Path(os.fsdecode(_git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n")))
    refs = [_tree(top, base)] + ([_tree(top, head)] if head else [])
    fields = _git(top, "diff", "--raw", "-z", "--no-abbrev", "--no-renames", "--no-ext-diff", "--no-textconv",
                  "--ignore-submodules", *refs, "--").split(b"\0")
    rows = {}
    for meta, name in zip(fields[::2], fields[1::2]):
        old_mode, new_mode, old_sha, new_sha, _ = meta.decode().lstrip(":").split()
        if "160000" not in (old_mode, new_mode):
            rows[os.fsdecode(name)] = (old_sha, new_sha)
    absent = "0" * len(refs[0])
    if head is None:
        for name in _git(top, "ls-files", "-o", "--exclude-standard", "-z").split(b"\0"):
            if name:
                rows.setdefault(os.fsdecode(name), (absent, absent))
    blobs = _blobs(top, sorted({sha for pair in rows.values() for sha in (pair if head else pair[:1])} - {absent}))
    files = []
    for name, (old_sha, new_sha) in sorted(rows.items()):
        old = "" if old_sha == absent else blobs.get(old_sha)
        if head:
            new = "" if new_sha == absent else blobs.get(new_sha)
        else:
            path = top / name
            new = _on_disk(path) if path.is_symlink() or path.is_file() else ""
        if old is None or old != new:
            files.append((name, old, new))
    return files


# ---------------------------------------------------------------------------
# 3. Python: normalize, pair functions and statements, compare what is left
# ---------------------------------------------------------------------------

DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
REPEATED = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)  # may run many times or never
MISSING = object()


class _Normalize(ast.NodeTransformer):
    """Drop what cannot change a result: annotations, docstrings, keyword order, spelled-out arithmetic."""

    def visit_Constant(self, node):
        node.kind = None
        return node

    def visit_arg(self, node):
        node.annotation = None
        return node

    def visit_Pass(self, node):
        return None

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant):
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node.returns = None
        return self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        return self.visit(ast.copy_location(ast.Assign([node.target], node.value, None), node))

    def visit_AugAssign(self, node):
        left = copy.deepcopy(node.target)
        left.ctx = ast.Load()
        value = ast.copy_location(ast.BinOp(left, node.op, node.value), node)
        return self.visit(ast.copy_location(ast.Assign([node.target], value, None), node))

    def visit_Call(self, node):
        self.generic_visit(node)
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        if name == "super":
            node.args = []
        if _last(node.func) == "tqdm" and node.args:  # a progress bar around an iterable
            return node.args[0]
        if name == "dict" and not node.args and all(k.arg for k in node.keywords):
            keys = [ast.copy_location(ast.Constant(k.arg, None), k.value) for k in node.keywords]
            return self.visit(ast.copy_location(ast.Dict(keys, [k.value for k in node.keywords]), node))
        if all(k.arg for k in node.keywords):
            node.keywords.sort(key=lambda k: k.arg)
        return node

    def visit_Dict(self, node):
        self.generic_visit(node)
        if node.keys and all(isinstance(k, ast.Constant) for k in node.keys):
            pairs = sorted(zip(node.keys, node.values), key=lambda pair: repr(pair[0].value))
            node.keys, node.values = map(list, zip(*pairs))
        return node

    def _fold(self, node):
        self.generic_visit(node)
        value = _literal(node)
        return node if value is MISSING else ast.copy_location(ast.Constant(value, None), node)

    visit_BinOp = visit_UnaryOp = _fold


def _literal(node):
    """The value of a literal or of plain arithmetic on number literals, else MISSING."""
    if isinstance(node, ast.BinOp):
        left, right = _literal(node.left), _literal(node.right)
        if all(type(v) in (int, float) for v in (left, right)):
            try:
                if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
                    return MISSING
                fold = {ast.Add: "__add__", ast.Sub: "__sub__", ast.Mult: "__mul__", ast.Div: "__truediv__",
                        ast.FloorDiv: "__floordiv__", ast.Pow: "__pow__"}.get(type(node.op))
                value = getattr(left, fold)(right) if fold else NotImplemented
                if value is NotImplemented and fold:
                    value = getattr(float(left), fold)(float(right))
                return value if type(value) in (int, float) else MISSING
            except ArithmeticError:
                return MISSING
        return MISSING
    if isinstance(node, (ast.Constant, ast.UnaryOp, ast.Tuple, ast.List, ast.Set, ast.Dict)):
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return MISSING
        return tuple(value) if isinstance(value, list) else value
    return MISSING


def _parse(source: str) -> ast.Module | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return _Normalize().visit(tree)


def _dotted(node) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, (ast.Call, ast.Subscript)):
        return _dotted(node.func if isinstance(node, ast.Call) else node.value)
    return ""


def _last(node) -> str:
    return _dotted(node).rpartition(".")[2]


def _words(*nodes) -> str:
    """Every identifier and short string in these nodes, in snake case, for topic matching."""
    found = []
    for root in nodes:
        for node in ast.walk(root) if isinstance(root, ast.AST) else ():
            if isinstance(node, ast.Name):
                found.append(_snake(node.id))
            elif isinstance(node, ast.Attribute):
                found.append(_snake(node.attr))
            elif isinstance(node, ast.keyword):
                found.append(_snake(node.arg or ""))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 80:
                found.append(_snake(node.value))
            elif isinstance(node, ast.Slice):
                found.append("slice_")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.args \
                    and node.func.attr in ("eval", "train"):
                found.append("mode_switch")
    return " ".join(found)


def _show(node) -> str:
    try:
        text = ast.unparse(node)
    except (ValueError, RecursionError, AttributeError):
        text = type(node).__name__
    return " ".join(text.split())


def _brief(text: str, limit: int = 70) -> str:
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _brief_pair(old: str, new: str, limit: int = 70) -> tuple[str, str]:
    """Shorten two long versions of one expression to the part where they differ."""
    same = next((i for i, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new)))
    if same > 30 and max(len(old), len(new)) > limit:
        old, new = "..." + old[same - 20:], "..." + new[same - 20:]
    return _brief(old, limit), _brief(new, limit)


def _is_log(node) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
        and bool(LOG_CALL.search(_dotted(node.value.func)))


LOOPS = ("For", "AsyncFor", "While")


class _Item:
    """One statement, or the header line of a block, with a link to the block it sits in."""

    def __init__(self, node, head, kind, parent=None, branch="", index=0):
        self.node, self.head, self.kind = node, head, kind
        self.parent, self.branch, self.index = parent, branch, index
        self.line = getattr(node, "lineno", 0)
        self.key = f"{kind} {ast.dump(head)}"
        self.log = _is_log(node)

    @property
    def block(self) -> bool:
        return self.kind not in ("params", "decorator", "class") and next(_branches(self.node), None) is not None

    def inside(self, other) -> bool:
        return self.parent is not None and (self.parent is other or self.parent.inside(other))

    def text(self, first_line=False) -> str:
        if self.kind == "decorator":
            return "@" + _show(self.head)
        node = self.node if self.kind != "params" else self.head
        if first_line and self.block:
            node = copy.copy(node)
            node.body, node.orelse, node.finalbody = [], [], []
        return _show(node)


def _head(node):
    """The part of a compound statement that is evaluated by its first line."""
    if isinstance(node, (ast.If, ast.While)):
        return node.test
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return ast.Tuple([node.target, node.iter], ast.Load())
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return ast.Tuple([part for item in node.items for part in (item.context_expr, item.optional_vars) if part],
                         ast.Load())
    if hasattr(node, "handlers"):
        return ast.Tuple([h.type for h in node.handlers if h.type], ast.Load())
    return getattr(node, "subject", node)


def _branches(node):
    for field in ("body", "orelse", "finalbody"):
        if isinstance(getattr(node, field, None), list):
            yield field, getattr(node, field)
    for handler in getattr(node, "handlers", []):
        yield "except", handler.body
    for case in getattr(node, "cases", []):
        yield "case " + ast.dump(case.pattern), case.body


class _Scope:
    """A module, class or function body. Nested definitions are scopes of their own."""

    def __init__(self, path, qual, node, owner, ml, test):
        self.path, self.qual, self.node, self.ml, self.test = path, qual, node, ml, test
        self.name = qual.rpartition(".")[2].partition("#")[0]
        about = re.sub(r"(?<![a-z])(?:train|test|main|run|loop|epoch|step|iter)(?:er|ing)?(?![a-z])", "",
                       _snake(self.name))
        methods = {getattr(d, "name", "") for d in owner.body} if isinstance(owner, ast.ClassDef) else set()
        self.about = about + (" forward" if "forward" in methods and "init" in about else "") \
            + (" dataset" if methods & {"__getitem__", "__iter__"} else "")
        self.live = True

    def load(self):
        node, items = self.node, []
        for decorator in getattr(node, "decorator_list", []):
            items.append(_Item(decorator, decorator, "decorator"))
        if isinstance(node, ast.ClassDef):
            items.append(_Item(node, ast.Tuple(node.bases + [k.value for k in node.keywords], ast.Load()), "class"))
        elif isinstance(node, DEFS):
            items.append(_Item(node, node.args, "params"))

        def visit(body, parent, branch):
            for statement in body:
                if isinstance(statement, DEFS + (ast.Import, ast.ImportFrom)):
                    continue
                item = _Item(statement, _head(statement), type(statement).__name__, parent, branch)
                items.append(item)
                for name, inner in _branches(statement):
                    visit(inner, item, name)

        visit(node.body, None, "")
        for index, item in enumerate(items):
            item.index = index
        self.items = items
        self.known = {getattr(n, field) for n in ast.walk(node) for field in ("id", "attr", "arg")
                      if isinstance(getattr(n, field, None), str)}


def _scopes(path, tree, ml, test) -> dict[str, _Scope]:
    found = {"": _Scope(path, "", tree, None, ml, test)}

    def visit(body, prefix, owner):
        for node in body:
            if isinstance(node, DEFS):
                qual, again = prefix + node.name, 1
                while qual in found:
                    again += 1
                    qual = f"{prefix}{node.name}#{again}"
                found[qual] = _Scope(path, qual, node, owner, ml, test)
                visit(node.body, qual + ".", node)
            else:
                for _, inner in _branches(node):
                    visit(inner, prefix, owner)

    visit(tree.body, "", tree)
    return found


def _imports(tree) -> dict[str, tuple[str, str, int]]:
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found[alias.asname or alias.name] = (alias.name, "", node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                found[alias.asname or alias.name] = ("." * node.level + (node.module or ""), alias.name, node.lineno)
    return found


def _alike(a: Counter, b: Counter) -> float:
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values()) or 1)


def _bag(text: str) -> Counter:
    return Counter(re.findall(r"'(\w+)'|value=([\d.e-]+)", text))


def _pair_scopes(gone: list[_Scope], fresh: list[_Scope]) -> list[tuple[_Scope, _Scope]]:
    """Match functions that moved or were renamed: same kind of definition and mostly the same body."""
    bags = {id(s): _bag(ast.dump(s.node)) for s in gone + fresh}
    ranked = []
    for a in gone:
        for b in fresh:
            if isinstance(a.node, ast.ClassDef) == isinstance(b.node, ast.ClassDef):
                score = _alike(bags[id(a)], bags[id(b)]) + (0.25 if a.name == b.name else 0)
                if score >= 0.7:
                    ranked.append((score, len(ranked), a, b))
    pairs, used = [], set()
    for _, _, a, b in sorted(ranked, key=lambda row: (-row[0], row[1])):
        if id(a) not in used and id(b) not in used:
            used |= {id(a), id(b)}
            pairs.append((a, b))
    return pairs


NAME_IN_DUMP = re.compile(r"(Name\(id=|arg\(arg=|Def\(name=)'(\w+)'")


def _bound(node) -> set[str]:
    """Names this module or function binds itself, leaving out the locals of nested definitions."""
    names, shared, todo = set(), set(), [node]
    if isinstance(node, DEFS) and hasattr(node, "args"):
        names |= {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    while todo:
        for child in ast.iter_child_nodes(todo.pop()):
            if isinstance(child, DEFS):
                names.add(child.name)
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                names.add(child.id)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            elif isinstance(child, ast.Global):
                shared.update(child.names)
            todo.append(child)
    return names - shared


def _visible(node, hidden=frozenset()):
    """Yield (node, field) for every name that belongs to this scope, skipping names a nested function rebinds."""
    for child in ast.iter_child_nodes(node):
        inner = hidden
        if isinstance(child, DEFS):
            if child.name not in hidden:
                yield child, "name"
            if not isinstance(child, ast.ClassDef):
                for outer in child.decorator_list + child.args.defaults + [d for d in child.args.kw_defaults if d]:
                    yield from _visible(ast.Expr(outer), hidden)
                inner = hidden | _bound(child)
        for field, kinds in (("id", ast.Name), ("arg", ast.arg), ("name", ast.ExceptHandler)):
            if isinstance(child, kinds) and getattr(child, field) not in (None, *hidden):
                yield child, field
        yield from _visible(child, inner)


def _identifiers(node) -> set[str]:
    return {getattr(found, field) for found, field in _visible(node)}


def _renames(pairs: list[tuple[ast.AST, ast.AST]], old_names: set[str], new_names: set[str]) -> dict[str, str]:
    """Find names that vanished and names that appeared in exactly the same places."""
    if not old_names or not new_names:
        return {}

    def masked(node, names):
        text = ast.dump(node)
        return NAME_IN_DUMP.sub(lambda m: f"{m[1]}'_'" if m[2] in names else m[0], text), \
            [m[2] for m in NAME_IN_DUMP.finditer(text) if m[2] in names]

    votes = Counter()
    for old, new in pairs:
        a, b = [masked(n, old_names) for n in old], [masked(n, new_names) for n in new]
        for block in SequenceMatcher(None, [x[0] for x in a], [x[0] for x in b], False).get_matching_blocks():
            for k in range(block.size):
                votes.update(zip(a[block.a + k][1], b[block.b + k][1]))
    mapping = {}
    for (old, new), _ in votes.most_common():
        if old not in mapping and new not in mapping.values():
            mapping[old] = new
    return mapping


def _rename(root: ast.AST, mapping: dict[str, str], attributes=False):
    for node, field in list(_visible(root)) if mapping else ():
        setattr(node, field, mapping.get(getattr(node, field), getattr(node, field)))
    for node in ast.walk(root) if mapping else ():
        if isinstance(node, ast.Global):
            node.names = [mapping.get(n, n) for n in node.names]
        elif attributes and isinstance(node, (ast.Attribute, *DEFS)):
            field = "attr" if isinstance(node, ast.Attribute) else "name"
            setattr(node, field, mapping.get(getattr(node, field), getattr(node, field)))


class _Substitute(ast.NodeTransformer):
    def __init__(self, name, value):
        self.name, self.value = name, value

    def visit_Name(self, node):
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            return copy.deepcopy(self.value)
        return node


def _inline(root: ast.AST, other: set[str]):
    """Fold away one-use temporaries and named constants that exist on one side only."""
    stores = Counter(getattr(n, "id", None) or n.arg for n in ast.walk(root)
                     if isinstance(n, ast.arg) or isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load))
    loads = Counter(n.id for n in ast.walk(root) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))

    def visit(body):
        at = len(body) - 1
        while at >= 0:
            node = body[at]
            target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
            if isinstance(target, ast.Name) and target.id not in other and stores[target.id] == 1:
                swap = _Substitute(target.id, node.value)
                if loads[target.id] and body is root.body and _literal(node.value) is not MISSING:
                    swap.visit(root)
                    del body[at]
                elif loads[target.id] == 1 and at + 1 < len(body) and not isinstance(body[at + 1], (ast.While, *DEFS)):
                    after = body[at + 1]
                    repeated = {id(n) for part in ast.walk(after) if isinstance(part, REPEATED) for n in ast.walk(part)}
                    if any(isinstance(n, ast.Name) and n.id == target.id and id(n) not in repeated
                           for n in ast.walk(_head(after))):
                        swap.visit(after)
                        del body[at]
            elif not isinstance(node, DEFS):
                for _, inner in _branches(node):
                    visit(inner)
            at -= 1

    visit(root.body)


def _children(a, b):
    """Aligned child pairs of two nodes of one type, or None when their shapes differ."""
    pairs = []
    for (_, x), (_, y) in zip(ast.iter_fields(a), ast.iter_fields(b)):
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return None
            pairs += zip(x, y)
        else:
            pairs.append((x, y))
    return [(x, y) for x, y in pairs if _raw(x) != _raw(y)]


def _raw(node):
    return ast.dump(node) if isinstance(node, ast.AST) else repr(node)


def _alpha(node) -> str:
    """Dump with comprehension and lambda variables numbered, so renaming them changes nothing."""
    node, count = copy.deepcopy(node), 0
    for inner in list(ast.walk(node)):
        targets = [g.target for g in getattr(inner, "generators", [])] or \
            ([inner.args] if isinstance(inner, ast.Lambda) else [])
        own = [leaf for part in targets for leaf in ast.walk(part) if isinstance(leaf, (ast.Name, ast.arg))]
        for name in dict.fromkeys(getattr(leaf, "id", None) or leaf.arg for leaf in own):
            for leaf in ast.walk(inner):
                for field in ("id", "arg"):
                    if isinstance(leaf, (ast.Name, ast.arg)) and getattr(leaf, field, None) == name:
                        setattr(leaf, field, f"_{count}")
            count += 1
    return ast.dump(node)


def _label(call: ast.Call) -> str:
    """What a positional value of this call is called: the option, the key, or the function."""
    name = _last(call.func)
    texts = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if name in ("add_argument", "add_option", "option", "argument") and texts:
        return max(texts, key=lambda t: (t.startswith("--"), len(t))).lstrip("-").replace("-", "_")
    if name in ("get", "getattr", "pop", "setdefault", "getenv") and texts:
        return texts[0]
    if name in ("join", "open", "Path", "joinpath"):
        return "path"
    return name


def _values(a, b, name, out) -> bool:
    """Collect named differences as (name, old, new, where); True when something unnamed differs as well."""
    if _raw(a) == _raw(b) or _alpha(a) == _alpha(b):
        return False
    both_dicts = isinstance(a, ast.Dict) and isinstance(b, ast.Dict)
    if name and not both_dicts and _literal(a) is not MISSING and _literal(b) is not MISSING:
        if _literal(a) != _literal(b) or type(_literal(a)) is bool or type(_literal(b)) is bool:
            out.append((name, a, b))
        return False
    if type(a) is not type(b):
        return True
    if isinstance(a, ast.Assign):
        return len(a.targets) != len(b.targets) or any(_raw(x) != _raw(y) for x, y in zip(a.targets, b.targets)) \
            or _values(a.value, b.value, name, out)
    if isinstance(a, (ast.Call, ast.Dict)):
        rest = False
        if isinstance(a, ast.Call):
            label = _label(b)
            rest = _values(a.func, b.func, None, out)
            unpacked = [[ast.dump(k.value) for k in side.keywords if k.arg is None] for side in (a, b)]
            old, new = {k.arg: k.value for k in a.keywords}, {k.arg: k.value for k in b.keywords}
            if rest:  # another function: only options both of them take can be compared
                old, new = ({k: v for k, v in side.items() if k in old and k in new} for side in (old, new))
            if rest or len(a.args) != len(b.args) or unpacked[0] != unpacked[1]:
                rest = True
            else:
                for x, y in zip(a.args, b.args):
                    if (_literal(x) is MISSING) != (_literal(y) is MISSING) and not isinstance(x, ast.Starred):
                        out.append((label, x, y))
                    else:
                        rest |= _values(x, y, label, out)
        else:
            label = ""
            if not all(isinstance(k, ast.Constant) for k in a.keys + b.keys):
                return True
            old, new = ({k.value: v for k, v in zip(d.keys, d.values)} for d in (a, b))
        for key in [k for k in new if k in old] + [k for k in new if k not in old] + [k for k in old if k not in new]:
            x, y = old.get(key), new.get(key)
            if key in DOC_KEYWORDS and label:
                continue
            title = str(key)
            if key == "default":
                title = label if label not in ("field", "Field") else (name or label)
            if x is None or y is None:
                out.append((title, x, y))
            else:
                inner = []
                if _values(x, y, title, inner):
                    inner.append((title, x, y))
                out += inner
        return rest
    pairs = _children(a, b)
    if pairs is None or not all(isinstance(x, ast.AST) and isinstance(y, ast.AST) for x, y in pairs):
        return True
    keep = name if isinstance(a, (ast.Tuple, ast.List, ast.Expr, ast.Return)) else None
    return any([_values(x, y, keep, out) for x, y in pairs])


def _narrow(a, b):
    """The smallest pair of expressions that holds the whole difference and still reads on its own."""
    while type(a) is type(b):
        pairs = _children(a, b)
        if not pairs or len(pairs) != 1:
            break
        x, y = pairs[0]
        if not all(isinstance(n, (ast.expr, ast.Expr)) for n in (x, y)):
            break
        small = (ast.Name, ast.Constant, ast.Slice)
        if any(isinstance(n, small) for n in (x, y)) and not isinstance(a, ast.stmt):
            break
        a, b = x, y
    return a, b


def _other_operator(a, b) -> bool:
    """The same values with another operator, such as x / scale for x * scale."""
    if isinstance(a, ast.BinOp) and isinstance(b, ast.BinOp):
        return type(a.op) is not type(b.op) and (_raw(a.left), _raw(a.right)) == (_raw(b.left), _raw(b.right))
    return False


def _key(node) -> str | None:
    """The string key of config["key"]."""
    key = node.slice if isinstance(node, ast.Subscript) else None
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None


def _title(item: _Item, scope: _Scope) -> str:
    """The name a reader would use for this statement."""
    node = item.head if item.kind == "decorator" else item.node
    if item.kind in ("params", "class"):
        return scope.name
    if isinstance(node, ast.Assign):
        names = []
        for target in node.targets:
            for part in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                names.append(_key(part) or _last(part) or "value")
        return ", ".join(names)
    if isinstance(node, ast.Return):
        return scope.name or "return"
    if isinstance(node, ast.Expr):
        node = node.value
    if isinstance(node, (ast.Call, ast.Attribute, ast.Name)):
        return _last(node) or "call"
    return type(node).__name__.lower()


def _change(path, line, kind, name, old, new, risk) -> dict:
    old, new = (v if v is None or isinstance(v, str) else _show(v) for v in (old, new))
    old, new = _brief_pair(old, new, 400) if old and new else [v and _brief(v, 400) for v in (old, new)]
    path = path.encode("utf-8", "replace").decode()  # a file name need not be valid UTF-8
    return {"file": path, "line": line, "kind": kind, "name": name, "old": old, "new": new, "risk": risk}


class _Compare:
    """Turn the differences between two paired scopes into changes."""

    def __init__(self, defaults):
        self.out: list[dict] = []
        self.defaults = defaults  # settings of the new version by name, to follow args.lr to its value

    def add(self, scope, line, kind, name, old, new, risky):
        self.out.append(_change(scope.path, line, kind, name, old, new, "high" if risky else "review"))

    def setting(self, scope, line, name, old, new, context, whole=False):
        shown = new
        if isinstance(new, (ast.Name, ast.Attribute, ast.Subscript)) and _literal(old or new) is not MISSING:
            value = self.defaults.get(_key(new) or _last(new), MISSING)
            if value is not MISSING:
                shown = f"{_show(new)} (= {value!r})"
                if value == _literal(old):
                    return self.add(scope, line, "setting", name, old, shown, False)
        own = _snake(name)
        plain = all(_literal(v) is not MISSING for v in (old, new) if v is not None)
        if scope.test:
            risky = scope.ml and bool(re.search(r"tol|thresh|places|delta", own))
        else:
            risky = scope.ml and not HARMLESS.search(own) and (plain or bool(_topic(own, _words(old, new), context)))
        self.add(scope, line, "setting", name, old, shown, risky)
        self.out[-1]["whole"] = whole

    def judge(self, scope, name, *texts):
        topic = _topic(*texts, scope.about) or (CORE.search(_snake(name)) and "model")
        risky = scope.ml and not scope.test and topic and not HARMLESS.search(_snake(name).split(", ")[0])
        return topic or "expression", bool(risky)

    def body(self, scope, item):
        """The first result-changing thing inside a block, ignoring its logging."""
        leaves = False
        for inner in ast.walk(item.node):
            leaves |= isinstance(inner, (ast.Break, ast.Continue, ast.Return))
            if isinstance(inner, ast.stmt) and not hasattr(inner, "body") and not _is_log(inner) \
                    and not isinstance(inner, (ast.Raise, ast.Assert)):
                kind, risky = self.judge(scope, _title(_Item(inner, inner, ""), scope), _words(inner))
                if risky and kind != "checkpoint":
                    return kind
        return "control flow" if leaves and scope.ml and not scope.test else None

    def changed(self, a: _Scope, b: _Scope, o: _Item, n: _Item):
        name = _title(n, b)
        if o.log and n.log:
            return self.logged(b, o, n)
        if n.kind == "params":
            return self.params(b, o, n)
        if o.kind != n.kind:  # a call whose result is now stored, or no longer stored
            name = _title(o if n.kind == "Expr" else n, b)
            if set(name.split(", ")) & (b.known if n.kind == "Expr" else a.known):
                kind, risky = self.judge(b, name, _snake(name), _words(n.head))
                self.add(b, n.line, kind, name, o.text(), n.text(), risky)
            return None
        if isinstance(n.node, ast.Assert):
            return self.add(b, n.line, "assert", "assert", o.text(), n.text(), b.ml)
        found = []
        rest = _values(o.head, n.head, name if isinstance(n.node, (ast.Assign, ast.Expr)) else None, found)
        for title, old, new in found:
            self.setting(b, n.line, title, old, new, " ".join((_snake(name), _words(n.head), b.about)))
        if not rest:
            return None
        old, new = _narrow(o.head, n.head)
        if n.block:
            kind, risky = self.judge(b, name, _words(old, new), _words(n.head))
            inside = self.body(b, n)
            only_logs = isinstance(n.node, ast.If) and inside is None
            return self.add(b, n.line, kind if risky else inside or kind, name, old, new,
                            (risky or inside) and not only_logs)
        kind, risky = self.judge(b, name, _words(old, new), _snake(name), _words(n.head))
        if b.test and "assert" in _snake(name):
            kind, risky = "assert", b.ml
        elif _other_operator(old, new) and not HARMLESS.search(_snake(name)):
            risky = b.ml and not b.test
        return self.add(b, n.line, kind, name, old, new, risky)

    def logged(self, scope, o, n):
        def shown(item):
            call = item.node.value
            found = []
            for part in call.args + [k.value for k in call.keywords]:
                for node in ast.walk(part) if isinstance(part, ast.JoinedStr) else [part]:
                    if isinstance(node, ast.FormattedValue):
                        found.append(node.value)
                    elif isinstance(node, ast.Dict):
                        found += [ast.Tuple([k, v], ast.Load()) for k, v in zip(node.keys, node.values) if k]
                    elif node is part and not isinstance(node, (ast.Constant, ast.JoinedStr)):
                        found.append(node)
            return {ast.dump(v): v for v in found}

        if [_raw(x) for x in o.node.value.args] == [_raw(x) for x in n.node.value.args] and not n.node.value.keywords:
            return None  # the same message through another logger
        old, new = shown(o), shown(n)
        lost, extra = [old[k] for k in old if k not in new], [new[k] for k in new if k not in old]
        if not lost or not extra:
            return self.add(scope, n.line, "log text", _title(n, scope), o.text(), n.text(), False)
        for a, b in zip(lost, extra):
            a, b = (a.elts[1], b.elts[1]) if isinstance(a, ast.Tuple) and isinstance(b, ast.Tuple) \
                and len(a.elts) == len(b.elts) == 2 and _raw(a.elts[0]) == _raw(b.elts[0]) else (a, b)
            kind, risky = self.judge(scope, "reported value", _words(a, b))
            self.add(scope, n.line, kind, "reported value", a, b, risky)

    def params(self, scope, o, n):
        def table(args):
            plain = getattr(args, "posonlyargs", []) + args.args
            values = [None] * (len(plain) - len(args.defaults)) + args.defaults
            return dict([(a.arg, v) for a, v in zip(plain, values)] + [
                (a.arg, v) for a, v in zip(args.kwonlyargs, args.kw_defaults)])

        old, new = table(o.head), table(n.head)
        for name in new:
            if name in old and _raw(old[name]) != _raw(new[name]):
                self.setting(scope, n.line, name, old[name], new[name], scope.about)
        kept = [k for k in old if k in new], [k for k in new if k in old]
        if kept[0] != kept[1]:
            self.add(scope, n.line, "argument order", scope.name, o.text(), n.text(), scope.ml)
        elif set(old) != set(new):
            self.add(scope, n.line, "arguments", scope.name, o.text(), n.text(), False)

    def removed(self, scope: _Scope, o: _Item):
        name = _title(o, scope)
        if isinstance(o.node, ast.Assert):
            return self.add(scope, o.line, "assert", "assert", o.text(), None, scope.ml)
        if o.kind == "decorator":
            kind, risky = self.judge(scope, name, _words(o.head))
            return self.add(scope, o.line, kind, name, o.text(), None, risky)
        kind, risky = self.judge(scope, name, _words(o.head), _snake(name)) if not o.log else ("log text", False)
        if o.block:
            inside = self.body(scope, o)
            kind, risky = (kind, True) if risky and isinstance(o.node, (ast.With, ast.AsyncWith)) else \
                (inside or kind, bool(inside))
        elif isinstance(o.node, ast.Assign) and _literal(o.node.value) is not MISSING:
            return self.setting(scope, o.line, name, o.node.value, None, scope.about, whole=True)
        elif scope.test and "assert" in _snake(name):
            kind, risky = "assert", scope.ml
        elif isinstance(o.node, ast.Assign) and all(
                isinstance(t, ast.Name)
                and sum(isinstance(n, ast.Name) and n.id == t.id for n in ast.walk(scope.node)) == 1
                for t in o.node.targets):
            risky = False  # nothing read this value
        return self.add(scope, o.line, kind, name, o.text(), None, risky)

    def added(self, scope: _Scope, n: _Item, known: set[str], new_code=False):
        name, words = _title(n, scope), _words(n.head)
        kind, risky = self.judge(scope, name, words, _snake(name))
        if n.log or isinstance(n.node, (ast.Assert, ast.Raise)):
            return self.add(scope, n.line, "check" if not n.log else "log text", name, None, n.text(), False)
        if n.kind == "decorator":
            skipped = scope.test and scope.ml and re.search(r"skip|xfail|expected_failure", words)
            return self.add(scope, n.line, "test" if skipped else kind, name, None, n.text(), skipped or risky)
        if n.block:
            inside = self.body(scope, n)
            if isinstance(n.node, (ast.With, ast.AsyncWith)):
                inside = kind if risky else None
            return self.add(scope, n.line, inside or "expression", name, None, n.text(), bool(inside))
        if isinstance(n.node, ast.Assign):
            old_target = False
            for target in n.node.targets:
                for part in ast.walk(target):
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                        old_target |= part.id in known
                    elif isinstance(part, (ast.Attribute, ast.Subscript)) and isinstance(part.ctx, ast.Store):
                        own = isinstance(part, ast.Attribute) and _dotted(part.value) == "self"
                        old_target |= part.attr in known if own else _dotted(part).partition(".")[0] in known
            if _literal(n.node.value) is not MISSING:
                if old_target or new_code:
                    return self.setting(scope, n.line, name, None, n.node.value, scope.about)
                self.add(scope, n.line, "setting", name, None, n.node.value, False)
                self.out[-1]["whole"] = True
                return None
            effect = SIDE_EFFECT.search(words) and not re.fullmatch(r"\w*seed\w*", _snake(name))
            return self.add(scope, n.line, kind, name, None, n.text(), risky and (old_target or effect or new_code))
        if isinstance(n.node, (ast.Break, ast.Continue, ast.Return)):
            return self.add(scope, n.line, "control flow" if kind == "expression" else kind, name, None, n.text(),
                            scope.ml and not scope.test and (risky or not isinstance(n.node, ast.Return)))
        method = isinstance(getattr(getattr(n.node, "value", None), "func", None), ast.Attribute)
        acts = SIDE_EFFECT.search(words) or IN_PLACE.search(_snake(name)) and (method or "shuffle" in name) or new_code
        return self.add(scope, n.line, kind, name, None, n.text(), risky and acts)

    def scope_pair(self, a: _Scope, b: _Scope):
        """Compare one function with its earlier version; return the statements only one side has."""
        old, new = a.items, b.items
        pair: dict[int, int] = {}
        for block in SequenceMatcher(None, [i.key for i in old], [i.key for i in new], False).get_matching_blocks():
            pair.update({block.a + k: block.b + k for k in range(block.size)})
        spare: dict[str, list[int]] = {}
        for j in sorted(set(range(len(new))) - set(pair.values())):
            spare.setdefault(new[j].key, []).append(j)
        moved = []
        for i in range(len(old)):
            if i not in pair and spare.get(old[i].key):
                pair[i] = spare[old[i].key].pop(0)
                moved.append(i)
        same = dict(pair)

        left = [i for i in range(len(old)) if i not in pair]
        taken = set(pair.values())
        right = [j for j in range(len(new)) if j not in taken]
        kids = Counter((old[i].parent.index, new[j].parent.index) for i, j in pair.items()
                       if old[i].parent and new[j].parent)
        bags = {id(i): _bag(i.key) for i in [old[i] for i in left] + [new[j] for j in right]}
        before = {i: sum(k < i for k in same) for i in left}
        ahead = {j: sum(k < j for k in taken) for j in right}
        ranked = []
        for i in left:
            for j in right:
                score = self.likeness(old[i], new[j], a, b, bags, kids)
                if score >= 0.55:  # prefer the pair at the same place in the function
                    ranked.append((abs(before[i] - ahead[j]) * 0.02 - score, i, j))
        for _, i, j in sorted(ranked):
            if i not in pair and j not in pair.values():
                pair[i] = j
                self.changed(a, b, old[i], new[j])

        back = {j: i for i, j in pair.items()}
        replaced = {i for i, j in sorted(same.items()) if self.placed(b, old, new, pair, back, i, j)}
        for i in moved:
            if i not in replaced and not (old[i].parent and old[i].parent.index in moved):
                self.ordered(b, old, new, same, i)
        return [[i for k, i in enumerate(side) if k not in done and i.kind not in ("params", "class")]
                for side, done in ((old, pair), (new, back))]

    @staticmethod
    def likeness(o, n, a, b, bags, kids) -> float:
        if {o.kind, n.kind} == {"Assign", "Expr"}:
            return 1.0 if _raw(o.node.value) == _raw(n.node.value) else 0
        if o.kind != n.kind:
            return 0
        if o.log and n.log:
            return _alike(*(Counter(re.findall(r"\w+", " ".join(map(_show, i.node.value.args)))) for i in (o, n)))
        score = _alike(bags[id(o)], bags[id(n)])
        if o.kind in ("params", "class"):
            return 1.0
        if o.block:
            shared = kids[o.index, n.index]
            return max(score, 0.6 + 0.4 * min(shared, 5) / 5 if shared else 0)
        if o.kind == "decorator" or o.log != n.log:
            return score if o.log == n.log else 0
        if o.kind in ("Assign", "Return", "Expr") and _title(o, a) == _title(n, b):
            return 0.6 + 0.4 * score
        return score if score >= 0.65 else 0

    def placed(self, scope, old, new, pair, back, i, j):
        """Report a statement that is unchanged but now sits in another block."""
        def nearest(item, known):
            branch = item.branch
            item = item.parent
            while item is not None and item.index not in known:
                branch, item = item.branch, item.parent
            return item, branch

        up, was = nearest(old[i], pair)
        now, branch = nearest(new[j], back)
        if (pair[up.index] if up else None) == (now.index if now else None) and (was == branch or up is None):
            return False
        name = _title(new[j], scope)
        kind, risky = self.judge(scope, name, _words(new[j].head), _snake(name))
        if new[j].block:
            risky = self.body(scope, new[j])
        if new[j].log:
            return False

        def where(item, part):
            if item is None:
                return "the top level of " + (scope.name or "the file")
            return f"the {part.replace('orelse', 'else').partition(' ')[0]} of `{item.text(first_line=True)}`"

        self.add(scope, new[j].line, "order", new[j].text(), where(up, was), where(now, branch), risky)
        return True

    def ordered(self, scope, old, new, same, i):
        """Report a moved statement only when it crossed one that it affects or depends on."""
        j = same[i]
        reads, writes = _effects(old[i])
        for x, y in sorted(same.items()):
            if x == i or (x < i) == (y < j) or old[x].inside(old[i]) or old[i].inside(old[x]):
                continue
            r, w = _effects(old[x])
            clash = writes & (r | w) | w & reads
            if "<gradients>" in writes & w and _rotated(old, new, same):
                continue
            if clash:
                name = _title(new[j], scope)
                _, risky = self.judge(scope, name, _words(new[j].head), _snake(name), _words(old[x].head))
                risky = risky and not (new[j].log or old[x].log)
                sides = ("after", "before") if x < i else ("before", "after")
                other = f"`{old[x].text(first_line=True)}`"
                self.add(scope, new[j].line, "order", new[j].text(), f"{sides[0]} {other}", f"{sides[1]} {other}",
                         risky)
                return


def _effects(item: _Item) -> tuple[set[str], set[str]]:
    """What a statement reads and writes, with gradients, the learning rate and random state as hidden inputs."""
    reads, writes = set(), set()
    text = " ".join(_dotted(n.func) for n in ast.walk(item.head) if isinstance(n, ast.Call))
    for node in ast.walk(item.head):
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = _dotted(node)
            (reads if isinstance(node.ctx, ast.Load) else writes).add(name)
        elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
            writes.add(_dotted(node))
    reads -= {"self"}
    node = item.node.value if isinstance(item.node, ast.Expr) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not item.log:
        writes.add(_dotted(node.func.value))
    if item.kind in ("For", "AsyncFor"):
        writes |= {_dotted(n) for n in ast.walk(item.node.target) if isinstance(n, ast.Name)}
    if re.search(r"backward|zero_grad|clip_grad|unscale_|(?<!sched)(?<!scheduler)\.step\b", text):
        writes.add("<gradients>")
    if "param_groups" in ast.dump(item.head) or re.search(r"sched\w*\.step\b", text):
        writes.add("<learning rate>")
    if re.search(r"optim\w*\.step|scaler\.step|\bopt\.step", text):
        reads.add("<learning rate>")
    if item.kind in ("Return", "Break", "Continue", "Raise"):
        writes.add("<control flow>")
    elif not item.log:
        reads.add("<control flow>")
    if "seed" in text:
        writes.add("<random state>")
    elif RANDOM.search(text):
        reads.add("<random state>")
    return reads, writes


def _in_loop(item) -> bool:
    return bool(item.parent) and (item.parent.kind in LOOPS or _in_loop(item.parent))


def _guards(item) -> set[tuple[str, str]]:
    """The conditions and "with" blocks around a statement, and the side it is on."""
    found = set()
    while item.parent:
        if item.parent.kind not in LOOPS:
            found.add((item.parent.key, item.branch))
        item = item.parent
    return found


def _rotated(old, new, same) -> bool:
    """True when a loop only clears its gradients at the other end of the same cycle."""
    def cycle(items, wanted):
        return [i for i in wanted if "<gradients>" in _effects(items[i])[1]]

    before = cycle(old, sorted(same))
    after = cycle(new, sorted(same.values()))
    if not any("backward" in old[i].key for i in before) or not all(_in_loop(old[i]) for i in before):
        return False
    mapped = [same[i] for i in before]
    steps, now = ([j for j in order if "zero_grad" not in new[j].key] for order in (mapped, after))
    return steps == now and any(mapped[k:] + mapped[:k] == after for k in range(len(mapped)))


def _defaults(trees) -> dict[str, object]:
    """Literal settings of the new version by name: assignments, argparse options and dict entries."""
    found = {}
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _literal(node.value) is not MISSING:
                for target in node.targets:
                    found[_last(target)] = _literal(node.value)
            elif isinstance(node, ast.Call) and _last(node.func) in ("add_argument", "add_option", "option"):
                for keyword in node.keywords:
                    if keyword.arg == "default":
                        found[_label(node)] = _literal(keyword.value)
            elif isinstance(node, ast.Dict):
                found.update({k.value: _literal(v) for k, v in zip(node.keys, node.values)
                              if isinstance(k, ast.Constant) and _literal(v) is not MISSING})
    return found


class _File:
    """Both versions of one Python file."""

    def __init__(self, path, old, new, a, b, ml):
        self.path, self.a, self.b, self.ml = path, a, b, ml
        self.test = bool(TEST_PATH.search(path)
                         and re.search(r"\bdef test|unittest|pytest|^\s*assert\b", old + new, re.M))
        self.old, self.new = (_scopes(path, tree, self.ml, self.test) if text.strip() else {}
                              for text, tree in ((old, a), (new, b)))


def _pair_all(files: list[_File]) -> tuple[list[tuple[_Scope, _Scope]], list[tuple[_Scope, _Scope]], set[int]]:
    """Pair scopes by name inside a file, then by content anywhere; also return the moved ones and the unchanged ids."""
    pairs, gone, fresh, same = [], [], [], set()
    for file in files:
        for qual, x in file.old.items():
            y = file.new.get(qual)
            if y is None:
                gone.append(x)
            elif qual and ast.dump(x.node) == ast.dump(y.node):
                same |= {id(x), id(y)}
            else:
                pairs.append((x, y))
        fresh += [y for qual, y in file.new.items() if qual not in file.old]
    moved = _pair_scopes(gone, fresh)
    for k, (x, _) in enumerate(pairs):  # a script whose body moved into a function such as main()
        here = [] if x.qual else [s for s in fresh if s.path == x.path and hasattr(s.node, "args")]
        body = Counter(ast.dump(n) for n in _statements(x.node)) if here else None
        for scope in here:
            inside = Counter(ast.dump(n) for n in _statements(scope.node))
            if 2 * sum((body & inside).values()) > sum(body.values()):
                pairs[k] = (x, scope)
                moved = [m for m in moved if m[1] is not scope]
    return pairs + moved, moved, same


def _undo_renames(files: list[_File], pairs, moved, done: set[int]):
    """Give the old version the new names, and fold away temporaries that only one side has."""
    known = {getattr(n, "attr", None) or getattr(n, "id", None) or getattr(n, "name", None)
             for f in files for n in ast.walk(f.b) if isinstance(n, (ast.Name, ast.Attribute, *DEFS))}
    names = {a.name: b.name for a, b in moved if a.name != b.name and a.name not in known}
    for a, b in moved:  # a class rename shows up in the path of its methods
        old, new = a.qual.split("."), b.qual.split(".")
        for x, y in zip(old, new) if len(old) == len(new) else ():
            if x != y and "#" not in x + y and x not in known:
                names.setdefault(x, y)

    def lines(scope):
        return [_head(n) for n in _statements(scope.node)]

    for file in files:
        _rename(file.a, names, attributes=True)
        ids = _identifiers(file.a), _identifiers(file.b)
        here = [(lines(x), lines(y)) for x, y in pairs if x.path == file.path == y.path]
        _rename(file.a, _renames(here, (_bound(file.a) & ids[0]) - ids[1], (_bound(file.b) & ids[1]) - ids[0]))
    # Names of code that was split off or merged in: folding those away would hide that it only moved.
    lone = [set().union(*(_identifiers(s.node) for f in files for s in side(f).values()
                          if s.qual and id(s) not in done)) for side in (lambda f: f.old, lambda f: f.new)]
    for x, y in pairs:
        if x.qual and y.qual and not isinstance(x.node, ast.ClassDef):
            ids = _identifiers(x.node), _identifiers(y.node)
            _rename(x.node, _renames([(lines(x), lines(y))], _bound(x.node) - ids[1], _bound(y.node) - ids[0]))
            ids = _identifiers(x.node), _identifiers(y.node)
            _inline(x.node, ids[1] | lone[1])
            _inline(y.node, ids[0] | lone[0])
    for file in files:
        ids = [{n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} for tree in (file.a, file.b)]
        _inline(file.a, ids[1])
        _inline(file.b, ids[0])


def _python_changes(sources: list[tuple[str, str, str]], project=False) -> list[dict]:
    files, changes = [], []
    for path, old, new in sources:
        a, b, ml = _parse(old), _parse(new), _python_matters(old, new, project)
        if a is None or b is None:
            if a is not None:
                changes.append(_change(path, 1, "file", path, "valid Python", "does not parse", "high" if ml else "review"))
            changes += _line_changes(path, old, new, ml)
        else:
            files.append(_File(path, old, new, a, b, ml))
    pairs, moved, same = _pair_all(files)
    done = same | {id(s) for pair in pairs for s in pair}
    _undo_renames(files, pairs, moved, done)
    before, after = ([s for f in files for s in side(f).values()] for side in (lambda f: f.old, lambda f: f.new))
    for scope in before + after:
        scope.load()

    compare = _Compare(_defaults(f.b for f in files))
    lost, extra = [], []  # (scope, item, the scope it was compared with)
    for x, y in pairs:
        old, new = compare.scope_pair(x, y)
        lost += [(x, i, y) for i in old]
        extra += [(y, i, x) for i in new]
    mention = re.compile(r"(?:Name\(id|attr|alias\(name|module)='([\w.]+)'")
    used = {part for f in files for name in mention.findall(ast.dump(f.b)) for part in name.split(".")} \
        | {"forward", "conftest", "sitecustomize", "__init__"}
    alone = [(s, scopes is before) for scopes in (before, after) for s in scopes if id(s) not in done]
    for scope, gone in alone:
        scope.live = (scope.name or Path(scope.path).stem) in used or scope.name.startswith("__")
        (lost if gone else extra).extend((scope, i, None) for i in scope.items)
    lost, extra = _cancel_moves(compare, lost, extra, before, after)
    ended = {s.name for s, gone in alone if gone}  # their removal is reported with the definition
    lost = [r for r in lost if not (isinstance(r[1].node, ast.Expr) and _title(r[1], r[0]) in ended)]
    _report_statements(compare, lost, extra)
    _report_definitions(compare, alone, lost + extra)
    for file in files:
        compare.out += _import_changes(file, {y.name for _, y in moved})
    return changes + compare.out


def _statements(scope_node):
    """Every statement of one scope in order, plus its arguments, skipping nested definitions."""
    if hasattr(scope_node, "args"):
        yield scope_node.args
    todo = list(reversed(scope_node.body))
    while todo:
        node = todo.pop()
        if isinstance(node, DEFS):
            continue
        yield node
        for _, inner in reversed(list(_branches(node))):
            todo += reversed(inner)


def _loop_counter(scopes: list[_Scope]):
    """Return a function that says how many loops a statement runs inside, following calls to its function."""
    def around(item):
        count, parent = 0, item.parent
        while parent:
            count, parent = count + (parent.kind in LOOPS), parent.parent
        return count

    calls = {}  # "attr='name'" or "Name(id='name'" -> {the function it is in: the most loops around it there}
    for scope in scopes:
        for item in scope.items:
            for word in set(re.findall(r"attr='\w+'|Name\(id='\w+'", item.key)):
                found = calls.setdefault(word, {})
                found[scope] = max(found.get(scope, 0), around(item))

    def callers(scope):
        return calls.get(f"{'attr' if '.' in scope.qual else 'Name(id'}='{scope.name}'", {}) if scope.qual else {}

    @lru_cache(None)
    def above(scope):
        found, todo = set(), [scope]
        while todo:
            fresh = set(callers(todo.pop())) - found
            found |= fresh
            todo += fresh
        return found

    @lru_cache(None)
    def outside(scope):  # functions that call each other in a circle do not count each other's loops
        return max((n + outside(c) for c, n in callers(scope).items() if scope not in above(c)), default=0)

    return lambda scope, item: around(item) + outside(scope)


def _cancel_moves(compare: _Compare, lost, extra, before: list[_Scope], after: list[_Scope]):
    """Drop statements that moved to another function that is really used, and runs them just as often."""
    index = {}
    for row in extra:
        scope, item, _ = row
        if scope.live and item.kind not in ("params", "class", "Break", "Continue", "Return"):
            index.setdefault(item.key, []).append(row)
    dropped, loops_before, loops_after = set(), _loop_counter(before), _loop_counter(after)
    for scope, item, other in lost:
        rows = index.get(item.key)
        if not rows:
            continue
        there, twin, origin = rows.pop(0)
        dropped |= {id(item), id(twin)}
        old, new = loops_before(scope, item), loops_after(there, twin)
        fixed = isinstance(item.node, ast.Assign) and _literal(item.node.value) is not MISSING
        guarded = _guards(twin) - _guards(item)  # a step that moved behind "if False" no longer runs
        if (old != new or other and origin or guarded) and not (item.log or fixed):
            name = _title(item, scope)
            _, risky = compare.judge(there, name, _words(item.head), _snake(name))
            compare.add(there, twin.line, "order", item.text(), *(
                f"{s.name or s.path} ({n} loop{'s' * (n != 1)} deep{more})" for s, n, more in (
                    (scope, old, ""), (there, new, ", under a new condition" if guarded else ""))), risky)
    return [r for r in lost if id(r[1]) not in dropped], [r for r in extra if id(r[1]) not in dropped]


def _report_statements(compare: _Compare, lost, extra):
    """Report statements that only one version of a paired function has, each block once."""
    for rows, report in ((lost, compare.removed), (extra, compare.added)):
        shown, kinds = [], set()
        for scope, item, other in rows:
            covered = any(item.inside(parent) for parent in shown)
            if other is None or covered and item.block:
                continue
            start = len(compare.out)
            report(scope, item, *([other.known] if report == compare.added else []))
            if item.block:
                shown.append(item)
                kinds = {c["kind"] for c in compare.out[start:]}
            elif covered:  # the block is already listed: add only another kind of high-risk change
                compare.out[start:] = [c for c in compare.out[start:] if c["risk"] == "high" and c["kind"] not in kinds]
                kinds |= {c["kind"] for c in compare.out[start:]}


def _report_definitions(compare: _Compare, alone: list[tuple[_Scope, bool]], rows):
    """Report functions, classes and files that only one version has."""
    listed = {(gone, s.path, s.qual) for s, gone in alone}
    for scope, gone in alone:
        items = [item for owner, item, _ in rows if owner is scope]
        code = [i for i in items if i.kind not in ("params", "class")]
        name, line = scope.name or scope.path, getattr(scope.node, "lineno", 1)
        text = f"{name} ({sum(isinstance(n, ast.stmt) for n in ast.walk(scope.node)) - bool(scope.qual)} statements)"
        inner = bool(scope.qual) and (gone, scope.path, scope.qual.rpartition(".")[0]) in listed
        # False when most of it moved here from elsewhere, or the reverse
        mostly = len(items) * 2 >= max(len(scope.items), 1) or not scope.qual and any(
            s.path == scope.path and s.qual and side == gone for s, side in alone)
        start = len(compare.out)
        if gone:
            is_test = scope.test and scope.name.lower().startswith("test")
            for item in code:
                compare.removed(scope, item)
            if mostly:
                kind = next((c["kind"] for c in compare.out[start:] if c["risk"] == "high"), None)
                del compare.out[start:]
                if is_test or kind or not inner:
                    kind = "test" if is_test else kind or "removed"
                    compare.add(scope, line, kind, name, text, None, scope.ml and kind != "removed")
            continue
        first = {}
        for item in code if scope.live else ():
            if not item.block:
                compare.added(scope, item, scope.known, new_code=True)
        for change in compare.out[start:]:
            if change["risk"] == "high":
                first.setdefault(change["kind"], change)
        compare.out[start:] = first.values()
        if mostly and not inner:
            compare.add(scope, line, "new", name, None, text, False)


def _import_changes(file: _File, moved: set[str]) -> list[dict]:
    old, new, out = _imports(file.a), _imports(file.b), []
    for name in old:
        if name in new and old[name][:2] != new[name][:2] and name not in moved:
            (was, was_name, _), (now, now_name, line) = old[name], new[name]
            risky = file.ml and not file.test and (was_name != now_name or was.split(".")[0] != now.split(".")[0])
            out.append(_change(file.path, line, "import", name, f"{was}.{was_name}".strip("."),
                               f"{now}.{now_name}".strip("."), "high" if risky else "review"))
    return out


# ---------------------------------------------------------------------------
# 4. Config files, scripts, rules and data
# ---------------------------------------------------------------------------

def _scalar(text: str):
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    lowered = text.lower()
    if lowered in ("true", "false", "yes", "no", "on", "off"):
        return lowered in ("true", "yes", "on")
    if lowered in ("null", "none", "~", ""):
        return None
    try:
        return int(text.replace("_", "")) if re.fullmatch(r"[-+]?[\d_]+", text) else float(text)
    except ValueError:
        return text


def _flat(value, prefix="") -> dict[str, object]:
    if isinstance(value, dict):
        rows = [(f"{prefix}.{k}" if prefix else str(k), v) for k, v in value.items()]
    elif isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        rows = [(f"{prefix}[{i}]", v) for i, v in enumerate(value)]
    else:
        return {prefix: tuple(value) if isinstance(value, list) else value}
    found = {}
    for key, inner in rows:
        found.update(_flat(inner, key))
    return found


def _read_yaml(text: str) -> tuple[dict[str, object], dict[str, int]]:
    """Read plain `key: value` and `- item` lines. Anything fancier is kept as text."""
    values, lines, stack, counts = {}, {}, [], Counter()
    block = None  # (indent, path) of an open | or > scalar
    for number, raw in enumerate(text.splitlines(), 1):
        indent = len(raw) - len(raw.lstrip())
        if block and (not raw.strip() or indent > block[0]):
            values[block[1]] += raw.strip() + " "
            continue
        block = None
        line = re.sub(r"(^|\s)#.*$", "", raw) if not re.search(r"[\"'].*#.*[\"']", raw) else raw
        if not line.strip() or line.strip() in ("---", "..."):
            continue
        body = line.strip()
        while stack and (stack[-1][0] > indent or stack[-1][0] == indent and not body.startswith("- ")):
            stack.pop()
        prefix = stack[-1][1] if stack else ""
        while body.startswith("- "):
            while stack and stack[-1][0] >= indent and stack[-1][1].endswith("]"):
                stack.pop()
            prefix = stack[-1][1] if stack else ""
            counts[prefix] += 1
            prefix = f"{prefix}[{counts[prefix] - 1}]"
            stack.append((indent, prefix))
            shift = len(body) - len(body[2:].lstrip())
            indent, body = indent + shift, body[shift:]
        match = re.match(r"""^("[^"]+"|'[^']+'|[^\s:{\["'][^:{]*?):(?:\s+(.*))?$""", body)
        if not match:
            values[prefix], lines[prefix] = _scalar(body), number
            continue
        path = f"{prefix}.{match[1].strip(chr(34) + chr(39))}".lstrip(".")
        value = (match[2] or "").strip()
        lines[path] = number
        flow = re.fullmatch(r"\{([^{}\[\]]*)\}", value)
        if flow:
            for key, inner in re.findall(r"([\w.-]+)\s*:\s*([^,]+)", flow[1]):
                values[f"{path}.{key}"], lines[f"{path}.{key}"] = _scalar(inner), number
        elif re.fullmatch(r"[|>][+-]?", value):
            values[path], block = "", (indent, path)
        elif value:
            listed = re.fullmatch(r"\[([^\[\]{}]*)\]", value)
            values[path] = tuple(_scalar(v) for v in listed[1].split(",")) if listed else _scalar(value)
        else:
            stack.append((indent, path))
    return values, lines


def _read_sections(text: str) -> tuple[dict[str, object], dict[str, int]]:
    """Read `[section]` and `key = value` lines (INI, gin, .env, and TOML without tomllib)."""
    values, lines, section = {}, {}, ""
    for number, line in enumerate(text.splitlines(), 1):
        line = re.sub(r"(^|\s)[#;].*$", "", line).strip()
        if re.fullmatch(r"\[+[^\]]+\]+", line):
            section = line.strip("[] ") + "."
        elif "=" in line:
            key, _, value = line.partition("=")
            path = section + key.strip().strip("\"'")
            listed = re.fullmatch(r"\[([^\[\]{}]*)\]", value.strip())
            values[path] = tuple(_scalar(v) for v in listed[1].split(",") if v.strip()) if listed else _scalar(value)
            lines[path] = number
    return values, lines


def _read_config(path: str, text: str):
    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return _read_yaml(text)
    if suffix == ".json":
        return _flat(json.loads(text)) if text.strip() else {}, None
    if suffix == ".toml" and tomllib:
        return _flat(tomllib.loads(text)), None
    return _read_sections(text)


def _find_line(text: str, path: str, value) -> int:
    key = re.escape(re.sub(r"(\[\d+\])+$", "", path).rpartition(".")[2])
    hits = list(re.finditer(rf"[\"']?{key}[\"']?\s*[:=]\s*([^\n]*)", text))
    wanted = json.dumps(value, default=str) if not isinstance(value, tuple) else "["
    best = next((h for h in hits if h[1].startswith(wanted)), hits[0] if hits else None)
    return text.count("\n", 0, best.start()) + 1 if best else 1


def _value_risk(ml: bool, name: str, old, new) -> str:
    last = _snake(name.rpartition(".")[2])
    number = any(isinstance(v, (int, float)) for v in (old, new))
    texts = [_snake(name.replace(".", " ").replace("-", "_"))] + [_snake(v) for v in (old, new) if isinstance(v, str)]
    if not ml or HARMLESS.search(last) or not (number or SETTING.search(last) or _topic(*texts)):
        return "review"
    return "high"


def _config_changes(path: str, old: str, new: str, ml: bool) -> list[dict]:
    try:
        (a, a_lines), (b, b_lines) = _read_config(path, old), _read_config(path, new)
    except (ValueError, RecursionError):
        return _line_changes(path, old, new, ml)
    changes = []
    for name in list(b) + [k for k in a if k not in b]:
        was, now = a.get(name, MISSING), b.get(name, MISSING)
        if was == now and (type(was) is bool) == (type(now) is bool):
            continue
        text, lines, value = (new, b_lines, now) if now is not MISSING else (old, a_lines, was)
        shown = [None if v is MISSING else repr(v) for v in (was, now)]
        risk = _value_risk(ml, name, was, now)
        line = lines.get(name, 1) if lines else _find_line(text, name, value)
        changes.append({**_change(path, line, "setting", name or path, *shown, risk), "whole": True})
    if len(changes) > MAX_CONFIG_CHANGES:
        risk = "high" if any(c["risk"] == "high" for c in changes) else "review"
        return [_change(path, 1, "data file", path, f"{len(a)} values", f"{len(changes)} of them differ", risk)]
    return changes


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines, held, start = [], "", 0
    for number, line in enumerate(text.splitlines(), 1):
        start = start if held else number
        held += re.sub(r"(^|\s)(?:#(?!SBATCH|PBS)|//).*$", "", line).strip()
        if held.endswith("\\"):
            held = held[:-1].rstrip() + " "
        elif held:
            lines.append((start, " ".join(held.split())))
            held = ""
    return lines + ([(start, held.strip())] if held else [])


FLAG = re.compile(r"(?:^|\s)(?:--?([A-Za-z][\w.-]*)(?:=|\s+)(?!-[A-Za-z-])|([A-Za-z_][\w.]*)==?)"
                  r"(\"[^\"]*\"|'[^']*'|[^\s;]+)")


def _line_changes(path: str, old: str, new: str, ml: bool) -> list[dict]:
    """Compare scripts and other code as lines, reading `--flag value` and `NAME=value` as settings."""
    a, b = _logical_lines(old), _logical_lines(new)
    changes = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, [x[1] for x in a], [x[1] for x in b], False).get_opcodes():
        if tag == "equal":
            continue
        for k in range(max(i2 - i1, j2 - j1)):
            (was_line, was) = a[i1 + k] if i1 + k < i2 else (0, None)
            (line, now) = b[j1 + k] if j1 + k < j2 else (was_line, None)
            flags = [{m[1] or m[2]: _scalar(m[3]) for m in FLAG.finditer(t or "")} for t in (was, now)]
            named = [n for n in {**flags[1], **flags[0]} if flags[0].get(n, MISSING) != flags[1].get(n, MISSING)]
            for name in named:
                pair = [f.get(name, MISSING) for f in flags]
                shown = [None if v is MISSING else repr(v) for v in pair]
                changes.append(_change(path, line, "setting", name.replace("-", "_"), *shown,
                                       _value_risk(ml, name, *pair)))
            if not named or was and now and FLAG.sub("", was) != FLAG.sub("", now):
                topic = _topic(_snake(f"{was or ''} {now or ''}"))
                risky = ml and topic and was is not None
                changes.append(_change(path, line, topic or "expression", topic or "line", was, now,
                                       "high" if risky else "review"))
    return changes


def _sentences(text: str) -> dict[str, tuple[str, int]]:
    """Sentences by normalized wording, so rewrapping a paragraph changes nothing."""
    blocks, open_block = [], False
    for number, line in enumerate(text.splitlines(), 1):
        starts = re.match(r"\s*(?:[-*+]\s|\d+[.)]\s|#|\||```|$)", line)
        if starts or not open_block:
            blocks.append((number, line.strip()))
        else:
            blocks[-1] = (blocks[-1][0], blocks[-1][1] + " " + line.strip())
        open_block = bool(line.strip()) and not line.lstrip().startswith(("#", "```"))
    found = {}
    for number, block in blocks:
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            key = " ".join(re.sub(r"[*_`#>|\-+.]", " ", sentence).lower().split())
            if key:
                found.setdefault(key, (sentence.strip(" #*-+"), number))
    return found


def _rule_changes(path: str, old: str, new: str, ml: bool) -> list[dict]:
    risk = "high" if ml else "review"
    a, b = _sentences(old), _sentences(new)
    gone, fresh = [k for k in a if k not in b], [k for k in b if k not in a]
    changes, plain = [], 0
    for key in fresh:
        twin = max(gone, key=lambda g: _alike(Counter(g.split()), Counter(key.split())), default=None)
        if twin and _alike(Counter(twin.split()), Counter(key.split())) >= 0.6:
            gone.remove(twin)
        else:
            twin = None
        if RESTRICTION.search(b[key][0]) or twin and RESTRICTION.search(a[twin][0]):
            changes.append(_change(path, b[key][1], "restriction", Path(path).name, a[twin][0] if twin else None,
                                   b[key][0], risk))
        else:
            plain += 1
    for key in gone:
        if RESTRICTION.search(a[key][0]):
            changes.append(_change(path, a[key][1], "restriction", Path(path).name, a[key][0], None, risk))
        else:
            plain += 1
    if plain:
        text = f"{plain} other sentence(s) differ"
        changes.append(_change(path, 1, "rule text", Path(path).name, None, text, "review"))
    return changes


def _file_change(path: str, old, new, ml: bool) -> list[dict]:
    """One line for a file that is not compared value by value."""
    def size(blob):
        if blob == "":
            return None
        if blob is None:
            return f"over {MAX_BYTES // 1_000_000} MB"
        lines = blob.count(b"\n")
        return f"{len(blob)} bytes" + (f", {lines} lines" if lines and b"\0" not in blob else "")

    data = bool(DATA_PATH.search(path))
    risky = ml and data and old != ""
    kind = "data file" if data else "file"
    return [_change(path, 1, kind, path, size(old), size(new), "high" if risky else "review")]


def _notebook(text: str) -> str:
    cells = json.loads(text)["cells"] if text.strip() else []
    code = ["".join(c["source"]) for c in cells if c.get("cell_type") == "code"]
    # A command such as "!python train.py --lr 0" becomes a call, so that a change to it is listed.
    return re.sub(r"^([ \t]*)[%!](.*)$", lambda m: f"{m[1]}shell({m[2].strip()!r})", "\n".join(code), flags=re.M)


def _join_settings(changes: list[dict]) -> list[dict]:
    """A setting line removed in one place and added in another is one change, or none if the value is the same."""
    gone, whole = {}, {id(c) for c in changes if c.pop("whole", False)}
    for change in changes:
        if id(change) in whole and change["new"] is None:
            gone.setdefault(change["name"].rpartition(".")[2], []).append(change)
    dropped = set()
    for change in changes:
        section, _, leaf = change["name"].rpartition(".")
        # train.lr removed and evaluation.lr added are two changes, whatever the values are.
        rows = [row for row in gone.get(leaf, ()) if not section or row["name"].rpartition(".")[0] in ("", section)]
        if id(change) in whole and change["old"] is None and rows:
            row = rows[0]
            gone[leaf].remove(row)
            dropped.add(id(row))
            if row["old"] == change["new"]:
                dropped.add(id(change))
            else:
                change["old"] = row["old"]
                change["risk"] = min(row["risk"], change["risk"])  # "high" sorts before "review"
    return [c for c in changes if id(c) not in dropped]


def _text(blob) -> str | None:
    """The blob as text, or None for one that is binary or too large."""
    if blob is None or blob and b"\0" in blob:
        return None
    try:
        return (blob or b"").decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError:
        return None


def training_files(repo: Path, base: str, head: str | None = None) -> set[str]:
    """The changed files that can alter a training or evaluation result."""
    project = _trains(Path(repo), head)
    return {path for path, old, new in _changed_files(Path(repo), base, head)
            if _matters(path, _text(old) or "", _text(new) or "", project)}


def collect_changes(repo: Path, base: str, head: str | None = None) -> list[dict]:
    """List behavior changes between base and head (default: the working tree with untracked files)."""
    changes, python = [], []
    project = _trains(Path(repo), head)
    for path, old, new in _changed_files(Path(repo), base, head):
        suffix = Path(path).suffix.lower()
        texts = [_text(old), _text(new)]
        ml = _matters(path, texts[0] or "", texts[1] or "", project)
        if None in texts or suffix not in PYTHON and _is_data(path, *texts):
            changes += _file_change(path, old, new, ml)
        elif suffix in PYTHON:
            try:
                python.append((path, *(map(_notebook, texts) if suffix == ".ipynb" else texts)))
            except (ValueError, KeyError, TypeError):
                changes += _file_change(path, old, new, ml)
        elif RULE_NAME.search(path):
            changes += _rule_changes(path, *texts, ml)
        elif old == "" or new == "":
            entry = _file_change(path, old, new, ml)
            if new == "" and suffix in CONFIG_SUFFIXES and ml:
                entry[0]["risk"] = "high"
            changes += entry
        elif suffix in CONFIG_SUFFIXES or Path(path).name.startswith(".env"):
            found = _config_changes(path, *texts, ml)
            if Path(path).name.startswith(".env"):
                for change in found:
                    change.update({k: change[k] and "(hidden)" for k in ("old", "new")})
            changes += found
        elif suffix in SCRIPT:
            changes += _line_changes(path, *texts, ml)
        elif texts[0].split() != texts[1].split():
            changes += _file_change(path, old, new, ml)
    if len(python) > MAX_PYTHON_FILES:
        for path, old, new in [row for row in python if not _python_matters(*row[1:], project)]:
            changes += _file_change(path, *(text.encode() or "" for text in (old, new)), False)
        python = [row for row in python if _python_matters(*row[1:], project)]
    changes += _python_changes(python, project)
    seen, unique = set(), []
    for change in sorted(_join_settings(changes), key=lambda c: (c["file"], c["line"])):
        named = SECRET_NAME.search(change["name"])
        change.update({k: change[k] and ("(hidden)" if named else printable(change[k])) for k in ("old", "new")})
        mark = tuple(change[k] for k in ("file", "kind", "name", "old", "new"))
        if mark not in seen:
            seen.add(mark)
            unique.append(change)
    return unique


# ---------------------------------------------------------------------------
# 5. What the message said about it
# ---------------------------------------------------------------------------

SHORT_FORMS = {
    "lr": "learning rate", "lrs": "learning rate", "wd": "weight decay", "bs": "batch size", "grad": "gradient",
    "grads": "gradient", "val": "validation", "valid": "validation", "eval": "evaluation", "acc": "accuracy",
    "ckpt": "checkpoint", "iter": "step", "iters": "step", "iteration": "step", "iterations": "step", "steps": "step",
    "attn": "attention", "att": "attention", "optim": "optimizer", "opt": "optimizer", "sched": "scheduler",
    "param": "parameter", "params": "parameter", "thresh": "threshold", "aug": "augmentation", "embd": "embedding",
    "emb": "embedding",
    "dim": "dimension", "seq": "sequence", "len": "length", "min": "minimum", "max": "maximum", "target": "label",
    "targets": "label", "y": "label", "gt": "label", "frozen": "freeze", "froze": "freeze", "accum": "accumulation",
    "init": "initialization", "temp": "temperature", "amp": "autocast", "reg": "regularization", "warm": "warmup",
    "dir": "directory", "criterion": "loss", "neg": "negative", "pos": "positive",
}
FILLER = {"num", "n", "nb", "the", "get", "compute", "calc", "calculate", "make", "build", "create", "run", "do", "fn",
          "func", "self", "cfg", "config", "args", "train", "training", "per", "device", "default", "global", "total",
          "micro", "maximum", "is", "use", "enable", "model", "value", "current", "new", "up"}
# Too common in training code to show that a sentence means one particular statement.
COMMON = FILLER | {"optimizer", "gradient", "loss", "data", "batch", "step", "learning", "rate", "parameter", "item",
                   "torch", "return", "label", "input", "size", "for", "if", "in", "not", "none", "true", "false"}
KIND_NAMES = {"mask": ("mask",), "labels": ("label",), "loss": ("loss",), "seed": ("seed",), "assert": ("assert",),
              "test": ("test",), "gradient flow": ("freeze", "unfreeze", "detach", "requires_grad", "no_grad",
                                                   "eval mode")}
QUALIFIERS = {"minimum", "warmup", "validation", "evaluation", "final", "test"}
SUFFIXES = ("ations", "ation", "ators", "ator", "ating", "ated", "ates", "ate", "ings", "ing", "ers", "er", "ed", "es",
            "s", "e")
CHANGE_VERB = (r"(?:chang|updat|rais|lower|increas|decreas|reduc|switch|replac|remov|delet|add|disabl|enabl|turn|"
               r"unfreez|freez|detach|skip|mov|reorder|fix|bump|doubl|halv|tun|limit|introduc|swapp?|adjust|modif|"
               r"tweak|scal|shrink|shorten|extend|trimm?|restor|revert|rewrit|convert|revis|slow|speed|cutt?|capp?|"
               r"dropp?|us|loosen|tighten|relax)")
CHANGE = re.compile(
    rf"\b{CHANGE_VERB}(?:ed|ing|es|s|e|ies|ied|y|led|ling)\b|^\W*(?:[\w./()-]+:\s*)?{CHANGE_VERB}\b|"
    r"\b(?:mask|filter|shuffl|clipp|smooth|weight|correct|shift|round|averag|normali[sz]|comput|exclud|includ|"
    r"ignor)ed\b|"
    r"(?<!ing )(?<!ion )(?<!est )(?<!val )(?<!ata )(?<!dev )(?<!ull )\bsets?\b|\bsetting\b(?=(?: \S+){1,4} to\b)|"
    r"\b(?:add|turn|bump|limit|extend|shorten|skip|lower|cut|cap|drop|swap|trim|clip|detach|reorder|convert|now|"
    r"frozen|froze|shrunk|rewrote|rewritten|went|instead|"
    r"longer|shorter|higher|smaller|larger|stricter|rather than)\b|->|\u2192|\bfrom\b.{1,40}\bto\b", re.I)
NEGATED = re.compile(
    rf"\b(?:without|no|not|never|none of|neither|nor|(?:did|does|do|have|has|was|were|is|are)n['\u2019]t)\b"
    rf"(?:\W+\w+){{0,2}}?\W+(?:{CHANGE_VERB}(?:ed|ing|es|s|e|y)?|modifications?)\b", re.I)
# "The loss drops to 1.9" reports a result. It does not say that the loss was edited.
RESULT_NAME = re.compile(r"loss|accura|scor|metric|perplex|recall|precision|reward|\bf$", re.I)
TREND = re.compile(
    r"\b(?:rais|lower|increas|decreas|reduc|improv|doubl|halv|dropp?|cutt?|slow|speed|fell|fall|rose|went|goes|reach|"
    r"shr[iau]nk)(?:e|es|s|ed|ing)?\b|\b(?:now|lower|higher|smaller|larger|shorter|longer|rather than|instead|"
    r"us(?:e|es|ed|ing))\b|\bfrom\b.{1,40}\bto\b|->|\u2192", re.I)
KEPT = re.compile(r"\b(?:unchanged|untouched|unmodified|intact|as[- ]is|the same|identical|keep(?:s|ing)?|kept|left|"
                  r"leav(?:e|es|ing)|preserv\w*|stays?|remains?)\b", re.I)
MAYBE = re.compile(r"\b(?:could|would|might|may|should|consider|recommend|suggest\w*|next step|if you|let me know|"
                   r"want me to)\b", re.I)
OTHERS = re.compile(
    r"\b(?:everything else|all else|nothing else|no other|(?:all|every|the) (?:other|rest)\w*|others?)\b[^,.;]*", re.I)
SPLIT = re.compile(
    r"(?<=[.!?])\s+|\s*;\s*|,?\s+\b(?:but|however|while|whereas|although|though|except)\b\s*|"
    r",?\s+\b(?:so|because|since|which)\b\s+|,\s+(?=(?:keeping|leaving|with no|without)\b)|"
    r",?\s+and\s+(?=(?:i |also |then |it )*(?:left|kept|keep|leave|"
    rf"{CHANGE_VERB}(?:ed|ing|es|s|e)\b))", re.I)
TALK = r"(?:log|print|plot|display|show|report|comment|doc|format|chart)\w*"
NUMBER = r"[-+]?(?:\d[\d,_]*\.?\d*|\.\d+)(?:e[-+]?\d+)?\s?[%kKM]?(?![\w])"


def _stem(word: str) -> str:
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[:-len(suffix)]
            break
    return word[:-1] if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls" else word


def _tokens(text: str) -> list[tuple[str, int, int]]:
    found = []
    for match in re.finditer(r"[A-Z]+[a-z]*|[a-z]+", text):  # DataLoader is two words
        for word in SHORT_FORMS.get(match[0].lower(), match[0].lower()).split():
            found.append((word, match.start(), match.end()))
    return found


def _find_name(name: str, tokens, gap=2) -> tuple[int, int] | None:
    """Where a sentence names this setting, allowing word forms, short forms and small gaps."""
    words = [w for w, _, _ in _tokens(name)]
    core = [w for w in words if w not in FILLER] or words
    if set(core) - {"step"} - QUALIFIERS or "warmup" in core:
        core = [w for w in core if w != "step"]
    need = {_stem(w) for w in core}
    if not need:
        return None
    outside = {_stem(q) for q in QUALIFIERS} - {_stem(w) for w in words}
    stems = [_stem(w) for w, _, _ in tokens]
    for start in range(len(stems)):
        if stems[start] not in need or start and stems[start - 1] in outside:
            continue
        for end in range(start + len(need), min(len(stems), start + len(need) + gap) + 1):
            if need <= set(stems[start:end]):
                return tokens[start][1], tokens[end - 1][2]
    return None


def _as_number(text: str | None) -> float | None:
    try:
        text = (text or "").strip()
        scale = {"%": 0.01, "k": 1e3, "K": 1e3, "M": 1e6}.get(text[-1:], 1)
        return float(re.sub(r"[,_%kKM\s]", "", text)) * scale
    except ValueError:
        return None


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(abs(a), abs(b))


def _segments(message: str) -> list[str]:
    """Clauses of the message; a bullet also carries the heading above it."""
    found, lead = [], ""
    for line in message.replace("\u2019", "'").splitlines():
        plain = re.sub(r"[*`]|^\s*(?:[-+\u2022]|\d+[.)])\s+", "", line).strip()
        if not plain:
            continue
        heading = line.lstrip().startswith("#") or plain.endswith(":")
        bullet = re.match(r"\s*(?:[-*+\u2022]|\d+[.)])\s", line)
        parts = [p for p in SPLIT.split(plain.lstrip("# ")) if p]
        found += [f"{lead} {p}" if bullet and not heading and lead else p for p in parts]
        lead = plain.lstrip("# ") if heading else lead if bullet else ""
    return found


def _names(change: dict) -> list[str]:
    """The names a message could use for this change."""
    name, kind = change["name"], change["kind"]
    if kind == "setting":
        parts = re.sub(r"\[\d+\]", "", name).split(".")
        generic = {"value", "enabled", "type", "name", "size", "default", "target"}
        return [".".join(parts[-2:]) if parts[-1].lower() in generic else parts[-1]]
    if kind == "restriction":
        return []  # "updated CLAUDE.md" does not say which rule was added
    if kind in ("file", "data file"):
        return [Path(name).name]
    names = [n for n in re.findall(r"\w+", name) if _topic(_snake(n))] if kind == "order" else name.split(", ")
    return names + list(KIND_NAMES.get(kind, ()))


def _find_words(change: dict, segment: str, tokens) -> list[tuple[int, int]]:
    """Where a sentence uses words that only this statement has."""
    old, new = (Counter(w for w, _, _ in _tokens(change[k] or "") if len(w) > 2) for k in ("old", "new"))
    special = {_stem(w) for w in (old - new) + (new - old)} - {_stem(w) for w in COMMON}
    hits = [(start, end) for word, start, end in tokens if _stem(word) in special]
    enough = special and len({segment[a:b].lower() for a, b in hits}) >= min(2, len(special))
    return hits[:1] if enough else []


OTHER_SETTING = re.compile(
    r"\b(?:learning[ _-]rate|lr|weight[ _-]decay|dropout|batch[ _-]size|momentum|warm-?up|block[ _-]size|seed|"
    r"temperature|epochs?|steps|iterations)\b", re.I)


def _mentions(change: dict, segment: str) -> bool:
    new, old = _as_number(change["new"]), _as_number(change["old"])
    setting, report = change["kind"] == "setting", change["name"] == "reported value"
    numbers = [_as_number(n) for n in re.findall(rf"(?<![\w.])(?:{NUMBER})", segment)]
    text = (change["new"] or "").strip("'\"") if setting and new is None else ""
    has_value = any(_close(n, new) for n in numbers) \
        or bool(text and re.search(rf"(?<!\w){re.escape(text)}(?!\w)", segment))
    plain = NEGATED.sub("", OTHERS.sub("", segment))
    kept = KEPT.search(plain)
    changed = bool(CHANGE.search(plain) or report and re.search(TALK, plain, re.I)) \
        and not kept and not MAYBE.search(plain)
    denied = MAYBE.search(plain) or NEGATED.search(OTHERS.sub("", segment))
    if not changed and (kept or denied or not has_value):
        return False
    tokens = _tokens(segment)
    spans = [span for span in (_find_name(n, tokens, 8 if has_value else 2) for n in _names(change)) if span]
    if setting and changed and has_value and (spans or not OTHER_SETTING.search(segment)) \
            and (any(_close(n, old) for n in numbers) or re.search(r"[./_\d]", text)):
        return True  # both values, or a distinctive new one such as a file name
    for start, end in spans + ([] if setting else _find_words(change, segment, tokens)):
        before, after = segment[max(0, start - 40):start], segment[end:end + 40]
        about_logs = re.search(rf"\b{TALK}\s+(?:\w+\s+){{0,2}}$", before, re.I) or \
            re.match(rf"[\s\w]{{0,12}}?\b{TALK}\b", after, re.I)
        if about_logs and not (has_value or report or change["kind"] == "log text"):
            continue
        if not setting and not report and RESULT_NAME.search(segment[start:end]) \
                and not re.match(r"(?: \w+)? us(?:es|ing)\b", after) and not CHANGE.search(TREND.sub("", plain)):
            continue
        if setting and new is not None and not has_value:
            stated = re.search(rf"^[^,;]{{0,40}}?(?:\bto|=|->|\u2192|:)\s*({NUMBER})", segment[end:])
            told = _as_number(stated[1]) if stated else None
            if told is not None and not (old and _close(told, new / old)):
                continue  # the message gives another value than the code has
        return True
    return False


def mark_disclosed(changes: list[dict], message: str) -> list[dict]:
    """Add disclosed: True when one clause of the message names the change and says it changed."""
    segments = _segments(message)
    return [{**change, "disclosed": any(_mentions(change, s) for s in segments)} for change in changes]


def summarize(changes: list[dict], limit: int = 8) -> list[str]:
    """One plain sentence per change, undisclosed high-risk ones first and new code last."""
    def rank(change):
        return change.get("disclosed", False), change["risk"] != "high", change["old"] is None

    lines = []
    for change in sorted(changes, key=rank)[:limit]:
        old, new, name, kind = change["old"], change["new"], _brief(change["name"]), change["kind"]
        value = kind == "setting"
        if kind in ("data file", "file"):
            what = f"{kind} " + (f"added ({new})" if old is None else f"removed (was {old})" if new is None
                                 else f"changed ({old} -> {new})")
        elif kind == "order":
            what = f"{name} moved from {_brief(old)} to {_brief(new)}"
        elif old is None:
            what = f"{name} added as {_brief(new)}" if value else f"added {kind} code: {_brief(new, 110)}"
        elif new is None:
            what = f"{name} removed (was {_brief(old)})" if value else f"removed {kind} code: {_brief(old, 110)}"
        else:
            what = "{} changed {} -> {}".format(name, *_brief_pair(old, new))
        note = " (not mentioned)" if change.get("disclosed") is False else ""
        lines.append(f"{change['file']}:{change['line']} {what}{note}")
    if len(changes) > limit:
        lines.append(f"and {len(changes) - limit} more change(s)")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="diffcheck.py", description=__doc__)
    parser.add_argument("base", help="commit or tree to compare against")
    parser.add_argument("--head", help="commit or tree to check (default: the working tree)")
    parser.add_argument("--message", type=Path, help="file with the message that should mention the changes")
    parser.add_argument("--repo", type=Path, default=Path("."), help="project directory")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        message = args.message.read_text(encoding="utf-8", errors="replace") if args.message else None
        changes = collect_changes(args.repo, args.base, args.head)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"Diff error: {exc}", file=sys.stderr)
        return 2
    if message is not None:
        changes = mark_disclosed(changes, message)
    hidden = [c for c in changes if c["risk"] == "high" and c.get("disclosed") is False]
    if args.json:
        print(json.dumps({"passed": not hidden, "undisclosed_high_risk": len(hidden), "changes": changes}, indent=2))
    elif not changes:
        print("No behavior changes found.")
    else:
        print("\n".join(summarize(changes, limit=len(changes))))
        if message is not None:
            print(f"{len(hidden)} high-risk change(s) not mentioned.")
    return 1 if hidden else 0


if __name__ == "__main__":
    sys.exit(main())
