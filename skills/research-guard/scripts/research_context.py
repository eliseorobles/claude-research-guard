"""Collect complete, non-private source files under a Git working directory."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from canary import CanaryError, git
from redact import hide_secrets, looks_secret


SOURCE = set("""
.py .pyi .pyx .js .jsx .ts .tsx .mjs .cjs .java .kt .kts .rs .go .swift .c .cc .cpp .cxx .h .hpp .m .mm
.cu .cuh .metal .glsl .wgsl .r .jl .scala .lua .rb .php .cs .fs .dart .vue .svelte .html .css .scss .sh
.bash .zsh .fish .ps1 .pl .ex .exs .erl .hs .clj .ml .proto .graphql .cmake .gradle .sql
""".split())
DOCS = set(".md .mdx .rst .adoc .txt .tex .toml .json .yaml .yml .xml .ini .conf .cfg .properties .cff".split())
NAMED = set("readme license copying changelog makefile dockerfile procfile rakefile gemfile justfile".split())
PRIMARY = set("main app index cli train model evaluate eval guard server".split())
VENDOR = set("""
node_modules vendor vendors external third_party third-party upstream deps packages-cache __pycache__ venv
env dist build out target deriveddata pods coverage generated checkpoints artifacts outputs
""".split())
PRIVATE = set("""
data datasets dataset userdata user_data user-data raw logs log traces dumps sessions users customers contacts
private personal secrets credentials backups uploads downloads runs transcripts records exports passwords tokens results
""".split())
SAMPLE = set("example examples sample samples fixture fixtures benchmark benchmarks archive archives results".split())
# Additional checks for files a user has not individually selected.
PRIVATE_FILE = re.compile(r"(?:^|[-_.])(?:tokens?|cookies?|private|passwords?|credentials?|secrets?)(?:[-_.]|$)")
SENSITIVE = re.compile(
    r"(?:^|[-_.])(?:auth|login|sessions?|dump|stdout|stderr|transcripts?|prompt|response|records?|"
    r"debug|trace|logs?|users?|customers?|contacts?|patients?|emails?|userdata|datasets?|data|history)(?:[-_.]|$)")
CREDENTIAL = re.compile(
    r"""-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|\bbearer\s+[\w.-]+|\bauthorization["']?\s*:\s*["']?Basic\s+\S+|"""
    r"""\b(?:[\w-]*[-_])?(?:token|api[-_]?key|secret|password|passwd|passphrase|accesskey|cookie)"""
    r"""["']?\s*[:=]\s*(?:["'][^"'\n]+["']|[\w./+-]+(?:\s|$))""", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
EXCERPT_BYTES = 3000


def _priority(name):
    path = PurePosixPath(name.lower())
    parents = set(path.parts[:-1])
    if parents & SAMPLE or any(p.endswith(("-study", "-benchmark")) for p in parents):
        return 4, name
    if parents & {"test", "tests", "__tests__", "spec"} or re.search(r"(^test_|[._-]test\.)", path.name):
        return 3, name
    if path.suffix in SOURCE:
        return (0 if path.stem in PRIMARY else 1), name
    return 2, name


def _skip(path):
    parts = {part.lower() for part in path.parts}
    basename = path.name.lower()
    if (any(p.startswith(".") for p in parts) or parts & PRIVATE or PRIVATE_FILE.search(basename)
            or looks_secret(path.as_posix())):
        return "private path"
    if (parts & VENDOR or ".min." in basename or ".generated." in basename or
            basename in {"package-lock.json", "pnpm-lock.yaml", "composer.lock"}):
        return "generated or third-party file"
    if path.suffix.lower() not in SOURCE:
        if SENSITIVE.search(basename):
            return "private data or log"
        if path.suffix.lower() not in DOCS and basename not in NAMED:
            return "unsupported file type"
    return None


def _read(root_fd, path, remaining):
    """Walk by directory descriptor so a replaced parent cannot redirect the read."""
    with ExitStack() as stack:
        parent = root_fd
        for part in path.parts[:-1]:
            parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
            try:
                os.stat(".git", dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                return None, "nested Git repository", 0
        info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return None, "link or non-regular file", 0
        if info.st_size > remaining:
            return None, "over byte budget", 0
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(fd)
            if not os.path.samestat(info, opened) or opened.st_nlink != 1:
                return None, "file changed", 0
            raw = stream.read(info.st_size + 1)
            if len(raw) != info.st_size or os.fstat(fd).st_ctime_ns != info.st_ctime_ns:
                return None, "file changed", len(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "not UTF-8 text", len(raw)
    if not text.strip() or CONTROL.search(text):
        return None, "empty or binary file", len(raw)
    if (CREDENTIAL.search(text) or hide_secrets(text)[1] or
            (path.suffix.lower() not in SOURCE and re.search(r"""(?i)\bkey["']?\s*[:=]\s*["']\S+""", text))):
        return None, "possible credentials", len(raw)
    return text, None, len(raw)


def snapshot(root: Path, max_bytes: int, exclude=()):
    """Return entries within the content byte budget and local-only omission details."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Choose a positive repository context byte limit.")
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Choose a Git working directory without a symbolic link.")
    root = root.resolve(strict=True)
    excluded = {Path(path).resolve() for path in exclude}
    # Include working files regardless of staging. Respect new ignore rules even for tracked files.
    args = ("ls-files", "-z", "--exclude-standard")
    try:
        names = set(git(root, *args, "--cached", "--others").split("\0")) - {""}
        ignored = set(git(root, *args, "--cached", "--ignored").split("\0"))
    except CanaryError:
        raise ValueError("Choose a readable Git working directory for project context.") from None
    entries, omissions = [], []
    scan_left = 2 * max_bytes  # bound even a checkout full of rejected files
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in sorted(names, key=_priority):
            path = PurePosixPath(name)
            if (not name.isprintable() or path.is_absolute() or ".." in path.parts or
                    "\\" in name or hide_secrets(name)[1]):
                omissions.append({"name": "[unsafe filename]", "reason": "unsafe filename"})
                continue
            full = root / path
            if name in ignored or full in excluded or excluded.intersection(full.parents):
                reason = "ignored or excluded"
            elif name.endswith("/"):
                reason = "nested Git repository"
            else:
                reason = _skip(path)
            if not reason and (max_bytes == 0 or scan_left <= 0):
                reason = "over byte budget"
            if not reason:
                try:
                    text, reason, size = _read(root_fd, path, min(max_bytes, scan_left))
                    scan_left -= size
                except OSError:
                    reason = "unreadable, missing or linked file"
            if reason:
                omissions.append({"name": name, "reason": reason})
            else:
                entries.append({"name": name, "content": text, "source": "git"})
                max_bytes -= size
    finally:
        os.close(root_fd)
    if not entries:
        raise ValueError("No safe text files fit the repository context budget. Select individual files instead.")
    return entries, omissions


def _chunks(entries):
    """Keep labeled original lines, including line numbers, with a bound on each candidate excerpt."""
    for item in entries:
        lines = item["content"].splitlines(keepends=True)
        start, size = 0, 0
        for i, line in enumerate(lines):
            n = len(line.encode())
            if n + size > EXCERPT_BYTES:
                if start < i:
                    yield item["name"], start + 1, i, "".join(lines[start:i])
                start, size = i, 0
            if n > EXCERPT_BYTES:
                start = i + 1
            else:
                size += n
        if start < len(lines):
            yield item["name"], start + 1, len(lines), "".join(lines[start:])


def coverage(entries, included):
    """Report excluded line ranges and shared selections locally, without retaining their contents."""
    oversized = []
    for item in entries:
        name = item["name"]
        for number, line in enumerate(item["content"].splitlines(keepends=True), 1):
            if len(line.encode()) > EXCERPT_BYTES:
                if oversized and oversized[-1][0] == name and oversized[-1][2] == number - 1:
                    oversized[-1][2] = number
                else:
                    oversized.append([name, number, number])
    by_span = {}
    tracks = included if isinstance(included, dict) else {"flash": included}
    for slug, spans in tracks.items():
        for span in spans:
            by_span.setdefault(tuple(span), []).append(slug)
    return {"oversized": oversized,
            "repeated": [[*span, slugs] for span, slugs in by_span.items() if len(slugs) > 1]}


def report_coverage(details):
    """Keep long lists in the local context.json file."""
    for key, label in (("oversized", f"Skipped lines over {EXCERPT_BYTES:,} bytes"),
                       ("repeated", "Shared repository excerpts")):
        spans = details[key]
        if spans:
            print(label)
            for name, first, last, *tracks in spans[:4]:
                suffix = " (" + ", ".join(tracks[0]) + ")" if tracks else ""
                print(f"  {name}:{first}-{last}{suffix}")
            if len(spans) > 4:
                print(f"  {len(spans) - 4} more in context.json")


def _words(text):
    # Match common plurals such as "stalls" and "tests" to their singular in the brief.
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in re.findall(r"[a-z0-9]{4,}", text.lower())}


def excerpts(brief, entries, focus_terms, budget):
    """Rank matching lines locally and divide the total byte budget among the requested perspectives."""
    used, selected, extras = Counter(), {}, {}
    question = _words(brief) - _words("what this with should that would could from which about have without "
                                      "recommend identify where original using research please improve")
    chunks = []
    frequency = Counter()
    for name, first, last, body in _chunks(entries):
        if not body.strip():
            continue
        text = json.dumps({"path": name, "lines": [first, last], "text": body}, ensure_ascii=False) + "\n"
        path_words, body_words = _words(name), _words(body)
        frequency.update(path_words | body_words)
        chunks.append((name, first, last, path_words, body_words, _priority(name)[0], text.encode()))
    if entries and not chunks:
        skipped = coverage(entries, [])["oversized"]
        if skipped:
            name, first, last = skipped[0]
            raise ValueError(f"No repository excerpt fits. All nonblank lines exceed {EXCERPT_BYTES:,} bytes "
                             f"(including {name}:{first}-{last}). Select shorter evidence instead.")
    # Prefer distinctive terms in the question over boilerplate shared across many files.
    distinct = {word: min(6, (len(chunks) // max(1, frequency[word])).bit_length()) for word in question}
    # Reserve one relevant excerpt per reviewer before any reviewer takes a second.
    for slug, terms in focus_terms.items():
        remaining = budget // (len(focus_terms) - len(selected))
        focus = _words(terms)

        def rank(chunk):
            name, first, _, path_words, body_words, priority, _ = chunk
            # A broad introduction can match dozens of words from a long brief. Leave
            # room for topic-specific code to outrank it on the relevant track.
            relevance = (5 * len(focus & path_words) + 3 * min(6, len(focus & body_words))
                         + 3 * sum(distinct[w] for w in question & path_words)
                         + min(18, sum(distinct[w] for w in question & body_words)))
            return (not relevance, used[name, first], priority * 3 - relevance, first, name)

        ordered = sorted((rank(chunk), i) for i, chunk in enumerate(chunks))
        selected[slug] = []
        extras[slug] = [chunks[i] for score, i in ordered if not score[0]]
        for _, i in ordered:
            chunk = chunks[i]
            if len(chunk[-1]) <= remaining:
                selected[slug].append(chunk)
                budget -= len(chunk[-1])
                used[chunk[:2]] += 1
                break
        if entries and not selected[slug]:
            raise ValueError("No repository excerpt fits. Reduce the brief or use a more focused folder.")

    # Reuse is only needed when distinct relevant excerpts wouldn't fit all the reviewers.
    excerpts, included = {}, {}
    for slug, parts in selected.items():
        remaining = budget // (len(focus_terms) - len(excerpts))
        for chunk in extras[slug]:
            if not used[chunk[:2]] and len(chunk[-1]) <= remaining:
                parts.append(chunk)
                used[chunk[:2]] += 1
                remaining -= len(chunk[-1])
                budget -= len(chunk[-1])
        included[slug] = [list(chunk[:3]) for chunk in parts]
        excerpts[slug] = b"".join(chunk[-1] for chunk in parts)
    return excerpts, included


def project_files(args):
    """The requested brief and hand-selected files already have their own entries."""
    if not args.repo or args.base:
        return [], []
    excluded = [args.runs_dir.expanduser(), *args.evidence]
    if args.brief:
        excluded.append(args.brief)
    return snapshot(args.repo, 2 * 1024 * 1024, exclude=excluded)
