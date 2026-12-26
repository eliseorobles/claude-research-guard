"""Inspect free disk space, reviewer availability and optional test app copies locally."""

import argparse
import json
import os
import shutil
import subprocess
import sys


def elapsed_seconds(value):
    """ps prints [[days-]hours:]minutes:seconds on macOS and Linux."""
    days, _, clock = value.rpartition("-")
    hours, minutes, seconds = ("0:" + clock if clock.count(":") == 1 else clock).split(":")
    return ((int(days or 0) * 24 + int(hours)) * 60 + int(minutes)) * 60 + int(seconds)


def process_counts(name, limit):
    # Request executable names, never arguments. Only aggregate matching rows for the current user.
    uid = os.geteuid()
    lines = subprocess.run(
        ["/bin/ps", "-Aww", "-o", "uid=", "-o", "pid=", "-o", "rss=", "-o", "etime=", "-o", "comm="],
        capture_output=True, text=True, errors="replace", timeout=5, check=True,
    ).stdout.splitlines()
    if not lines:
        raise ValueError("empty process table")
    count, rss, oldest = 0, 0, None
    for line in lines:
        owner, pid, size, elapsed, executable = line.split(None, 4)
        if int(owner) != uid:
            continue
        if sys.platform.startswith("linux"):
            # Linux comm may be renamed or truncated to 15 bytes.
            try:
                executable = os.readlink(f"/proc/{int(pid)}/exe")
            except FileNotFoundError:
                continue  # The process exited or is already a zombie.
        if os.path.basename(executable) == name:
            count += 1
            rss += int(size)
            oldest = max(oldest or 0, elapsed_seconds(elapsed))
    return {"name": name, "count": count, "total_rss_mib": round(rss / 1024, 2),
            "oldest_elapsed_seconds": oldest, "max_copies": limit, "over_limit": limit is not None and count > limit}


def inspect_health(name, limit):
    issues = []
    report = {"reviewers": {key: bool(shutil.which(key)) for key in ("codex", "agy")},
              "disk_free_bytes": None, "process": None, "errors": issues}
    try:
        report["disk_free_bytes"] = shutil.disk_usage(".").free
    except OSError:
        issues.append("Could not measure free space in the current directory.")
    if name:
        try:
            report["process"] = process_counts(name, limit)
        except (OSError, ValueError, subprocess.SubprocessError):
            issues.append("Could not inspect processes with ps. Check local process access.")
    if issues:
        report.update(status="incomplete", next_action="Restore access and repeat this check before retrying tests.")
    elif report["process"] and report["process"]["over_limit"]:
        report.update(status="check", next_action="Check which copies belong to the test run. Verify teardown "
                      "with one targeted test before launching more copies.")
    else:
        report.update(status="ok", next_action="Run one targeted test and confirm the app closes after teardown."
                      if name else "Use --process NAME to count copies of a test app before and after one test.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="research-guard health", description=__doc__)
    parser.add_argument("--process", metavar="NAME", help="exact executable basename owned by your user")
    parser.add_argument("--max-copies", type=int, metavar="N", help="flag more than N matching processes")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    name, limit = args.process, args.max_copies
    if name is not None and (not name.strip() or "/" in name or not name.isprintable()):
        parser.error("--process expects an executable basename without a path")
    if limit is not None and (name is None or limit < 0):
        parser.error("--max-copies expects a nonnegative count and requires --process")
    report = inspect_health(name, limit)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["status"].upper(), "-", report["next_action"])
        for issue in report["errors"]:
            print(issue)
        if report["disk_free_bytes"] is not None:
            print(f"Current directory has {report['disk_free_bytes'] / 2**30:.2f} GiB free.")
        for reviewer, present in report["reviewers"].items():
            print(f"{reviewer} is {'available' if present else 'missing'} on PATH.")
        stats = report["process"]
        if stats:
            oldest = stats["oldest_elapsed_seconds"]
            age = f"{oldest} s" if oldest is not None else "n/a"
            cap = f" (limit {limit})" if limit is not None else ""
            copies = "copy" if stats["count"] == 1 else "copies"
            print(f"{name} has {stats['count']} {copies} for your user{cap}, "
                  f"{stats['total_rss_mib']:.2f} MiB summed RSS, oldest {age}.")
    return {"ok": 0, "check": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
