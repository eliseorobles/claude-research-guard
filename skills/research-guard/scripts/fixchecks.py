"""Run trusted checks on disposable copies with the user's OS permissions.

Exclude secret-looking filenames. File contents are copied verbatim, including any embedded secrets.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from uuid import uuid4

from canary import CanaryError, git
from providers import _stop_process
from redact import looks_secret


MAX_FILE, MAX_TOTAL, MAX_FILES = 64 << 20, 512 << 20, 50_000
OMIT = {".git", ".research-guard", "__pycache__"}
UNSUPPORTED = "I can't verify individual tests for this command. Use python -m unittest or pytest."


def _stamp(root, name):
    """Catch replacements, changes and links, including a link replacing a parent directory."""
    path = root / name
    try:
        if any((root / parent).is_symlink() for parent in Path(name).parents):
            return None
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None  # tracked deletions
    if stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        return None  # submodule, nested repository or symlink
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Cannot safely copy a special file or hard link: {name}")
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_mode, info.st_size


def _inputs(root):
    try:
        names = git(root, "ls-files", "-coz", "--exclude-standard").split("\0")
    except CanaryError as error:
        raise ValueError(str(error)) from error
    files, total = {}, 0
    for name in sorted(set(names) - {""}):
        if name.endswith(("/", ".pyc", ".pyo")) or OMIT.intersection(Path(name).parts) or looks_secret(name):
            continue
        stamp = _stamp(root, name)
        if stamp is None:
            continue
        files[name] = stamp
        total += stamp[-1]
        if stamp[-1] > MAX_FILE or total > MAX_TOTAL or len(files) > MAX_FILES:
            raise ValueError(f"Check snapshot too large at {name}. Use a smaller checkout or ignore generated files "
                             f"(limits: {MAX_FILE >> 20} MiB per file, {MAX_TOTAL >> 20} MiB total, {MAX_FILES} files).")
    return files


def _copy(root, work, files, before, after):
    copied, total = {}, 0
    for name, stamp in files.items():
        if _stamp(root, name) != stamp:
            raise ValueError(f"Project input changed before the check: {name}")
        fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            content = stream.read(stamp[-1] + 1)
        if len(content) != stamp[-1] or _stamp(root, name) != stamp:
            raise ValueError(f"Project input changed while copying: {name}")
        if name in before:
            if content != before[name].encode("utf-8"):
                raise ValueError(f"Proposed fix is stale. Read {name} again.")
            content = after[name].encode("utf-8")
        total += len(content)
        if len(content) > MAX_FILE or total > MAX_TOTAL:
            raise ValueError("Proposed changes exceed the check snapshot size limits.")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
        target.chmod(stamp[-2] & 0o777)
        copied[name] = _stamp(work, name)
    return copied


def _empty_suite(log):
    """Check the whole saved-command log with bounded memory."""
    prior = None
    with log.open("rb") as stream:
        for raw in iter(lambda: stream.readline(4096), b""):
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("utf-8", "replace")).strip(" =\t\r\n")
            if not line:
                continue
            if prior and line == f"OK (skipped={prior[1]})":
                return True
            prior = re.fullmatch(r"Ran (\d+) tests? in \d+(?:\.\d+)?s", line)
            if prior and prior[1] == "0":
                return True
            if re.fullmatch(r"collected 0 items?|0 passed, 0 failed(?:, \d+ skipped)?(?: in \d+(?:\.\d+)?s)?|"
                            r"(?:no tests ran|\d+ skipped) in \d+(?:\.\d+)?s", line):
                return True
    return False


class NeedsPreview(ValueError):
    """There isn't enough evidence to apply the proposal automatically."""


class AlreadyPassing(NeedsPreview):
    """A test that already passes cannot establish that the proposed edit fixed it."""


def runner(argv):
    """Identify supported test commands without guessing about wrappers or custom scripts."""
    name = Path(argv[0]).name
    if re.fullmatch(r"python[\d.]*", name) and argv[1:3] in (["-m", "unittest"], ["-m", "pytest"]):
        return argv[2]
    if name in ("pytest", "py.test"):
        return "pytest"
    return None


def _instrument(home, argv, env, kind):
    """Load a fresh private runner or plugin. Never import a project's testproof.py."""
    plugin = home / ("_guard_" + uuid4().hex + ".py")
    plugin.write_bytes(Path(__file__).with_name("testproof.py").read_bytes())
    if kind == "unittest":
        argv = [argv[0], "-I", "-B", str(plugin), *argv[3:]]
    else:
        env["PYTHONPATH"] = str(home)
        at = 3 if argv[1:3] == ["-m", "pytest"] else 1
        argv = [*argv[:at], "-p", plugin.stem, *argv[at:]]
    return argv, plugin.with_suffix(".json")


def _evidence(path, code):
    """An exit code alone cannot tell us whether the original failure was tested."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 8 << 20:
                raise ValueError
            results = json.load(stream)
        if not isinstance(results, list) or code not in (0, 1):
            raise ValueError
        seen = set()
        failed = False
        for row in results:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError
            name, status = row
            if not isinstance(name, str) or not name.strip() or name in seen or status not in ("passed", "failed"):
                raise ValueError
            seen.add(name)
            failed |= status == "failed"
        if not seen or failed != bool(code):
            raise ValueError
        return seen
    except (ValueError, OSError, RecursionError):
        raise NeedsPreview("I couldn't confirm which tests ran and how they finished. "
                           "Check test selection and setup.") from None


def _run(work, home, argv, log, timeout, baseline=False):
    # Never forward credentials, Python import paths, Git settings or the user's home directory.
    env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(home), "TMPDIR": str(home),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
    kind = runner(argv)
    if kind:
        argv, proof = _instrument(home, argv, env, kind)
    elif baseline:
        raise NeedsPreview(UNSUPPORTED)
    with log.open("xb") as stream:
        try:
            process = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            stream.write(f"Could not start check: {error.strerror}\n".encode())
            raise ValueError(f"Could not start check. See {log.name}.") from error
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ValueError(f"Check timed out after {timeout}s. See {log.name}.") from None
        finally:
            _stop_process(process)
    if not kind and _empty_suite(log):
        raise ValueError(f"No tests ran or all were skipped. Check test selection in {log.name}.")
    # Both pytest and newer unittest versions use exit 5 when no tests ran.
    if kind and code == 5:
        raise NeedsPreview(f"{kind} found no tests to run. Check test selection in {log.name}.")
    if code and (not baseline or code < 0 or code in (126, 127)):
        raise ValueError(f"Check failed with exit code {code}. See {log.name}.")
    if kind:
        seen = _evidence(proof, code)
        if baseline and not code:
            raise AlreadyPassing("The test already passes without this fix.")
        return seen


def validate(root: Path, before: dict[str, str], after: dict[str, str], checks: list[list[str]],
             output: Path, timeout: int, *, reproduce=False) -> list[str]:
    """Run each check in a fresh copy and verify both sets of inputs stayed put."""
    if not checks or any(not isinstance(argv, list) or not argv or not argv[0] or
                         not all(isinstance(arg, str) and "\0" not in arg for arg in argv) for argv in checks):
        raise ValueError("Provide at least one check as a nonempty argument list.")
    if timeout <= 0 or before.keys() != after.keys():
        raise ValueError("Checks require a positive timeout and matching sets of editable files.")
    root = root.resolve()
    for argv in checks:
        if any(arg == str(root) or arg.startswith(str(root) + os.sep) for arg in argv):
            raise ValueError("Use relative project paths in checks so they test the proposed copy.")
    files = _inputs(root)
    if not before.keys() <= files.keys():
        raise ValueError("Editable file missing or excluded from checks: " + min(before.keys() - files.keys()))
    messages = []
    steps = list(enumerate(checks, 1))
    if reproduce:
        steps.insert(0, (0, checks[0]))
    for number, argv in steps:
        log = output / (f"check-{number}.log" if number else "before.log")
        with tempfile.TemporaryDirectory(prefix="research-guard-check-") as tmp:
            work, home = (Path(tmp).resolve() / part for part in ("project", "home"))
            work.mkdir()
            home.mkdir()
            copied = _copy(root, work, files, before, after if number else before)
            observed = _run(work, home, argv, log, timeout, number == 0)
            for name, stamp in copied.items():
                if _stamp(work, name) != stamp:
                    raise ValueError(f"Check {number} altered its input {name}. See {log.name}.")
        if _inputs(root) != files:
            raise ValueError("Project inputs changed during validation. Review the latest files and retry.")
        if number == 0:
            original = observed
        elif reproduce and number == 1 and not original.issubset(observed):
            raise NeedsPreview("I couldn't confirm the same tests passed. Some tests disappeared or were skipped.")
        messages.append(f"Check {number} passed ({log.name})." if number else "The original failed (before.log).")
    return messages
