"""Recognize secrets by file name, by setting name and by the form of the value."""
from __future__ import annotations

import re

SECRET_PART = re.compile(
    r"\.env|.*\.env(\.|$)|.*credentials?|auth\.json$|\.(netrc|npmrc|pypirc|pgpass|htpasswd)$|id_(rsa|dsa|ecdsa|ed25519)|kubeconfig"
    r"|.*\.(pem|p12|pfx|jks|keystore|tfvars|tfstate)$|.*passw(or)?ds?([^a-z]|$)|.*service[-_]?account"
    r"|(.*[^a-z])?(keys?|secrets?)([^a-z]|$)|(.*[^a-z])?(auth|access|api|refresh|bearer|hf|gh|github)[-_]?tokens?([^a-z]|$)",
    re.I)
SECRET_NAME = re.compile(
    r"(?:api|access|auth|private|secret|signing|encryption)[_-]?keys?(?![a-z])|secret|passw(?:or)?d|passphrase|"
    r"credential|(?:auth|access|api|refresh|bearer|hf|gh|github|gitlab|slack|wandb|openai)[_-]?token(?![a-z])", re.I)
# NAME=value, "name": "value" and --name value, for a name like the ones above.
SECRET_PAIR = re.compile(
    rf"((?:{SECRET_NAME.pattern})[\w-]{{0,40}}[\"']?(?:\s*[=:]\s*|\s+(?=[\w\"'])))([\"']?)[^\s\"',;)]+", re.I)
# Only lines that look like key data go: code between two key markers has to stay visible to reviewers.
_BREAK = r"(?:\\[nr]|[\s\"'])+(?:[+-][\s\"']*)?"
_LINE = rf"{_BREAK}[A-Za-z0-9+/]{{40,}}={{0,2}}(?![A-Za-z0-9+/]|[ \t]*[=.,:(\[])"
# The short last line. In a diff that replaces a key, the lines of the new key follow it.
_LAST = rf"{_BREAK}(?!(?:break|continue|pass|raise|return)\b)[A-Za-z0-9+/]+={{0,2}}(?=(?:{_BREAK})?-----END|{_LINE})"
SECRET_VALUE = re.compile(
    rf"(?<=PRIVATE KEY-----)(?:{_BREAK}(?:Proc-Type:|DEK-Info:)[^\n]*)*{_LINE}(?:{_LINE}|{_LAST})*|"
    r"\b(?:sk-[\w-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{40,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{30,}|"
    r"xox[abprs]-[\w-]{10,}|AIza[\w-]{35}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,})")

SECRET_URL = re.compile(r"(://[^\s/:@]+:)[^\s/@]+(?=@)")  # the password in https://user:password@host
# Text given to such a name. Numbers and code stay: reviewers have to see them.
SECRET_TEXT = re.compile(
    rf"((?:{SECRET_NAME.pattern})[\w-]{{0,40}}[\"']?\s*[=:]\s*)(?:\"[^\"\n\s]{{6,}}\"|'[^'\n\s]{{6,}}'|"
    r"(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[\w/+-]{12,}(?=\s|$))", re.I | re.M)


def looks_secret(path):
    parts = path.split("/")
    # Python source is reviewed unless "key" is a whole word in its name: keypoints.py is not a key.
    return (any(SECRET_PART.match(part) for part in parts)
            or "key" in parts[-1].lower() and not parts[-1].endswith(".py"))


def hide_secrets(text: str) -> tuple[str, int]:
    """Blank private keys, tokens of well-known forms and plain passwords; also say how many."""
    total = 0
    for pattern, kept in ((SECRET_VALUE, ""), (SECRET_TEXT, r"\1"), (SECRET_URL, r"\1")):
        text, count = pattern.subn(kept + "[secret removed]", text)
        total += count
    return text, total


def printable(text: str) -> str:
    """The text without any value given to a secret-looking name, for a message on screen."""
    text = SECRET_PAIR.sub(r"\1\2(hidden)", text)
    return SECRET_URL.sub(r"\1(hidden)", SECRET_VALUE.sub("(hidden)", text))
