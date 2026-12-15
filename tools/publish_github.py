"""User-run Git CLI publication. --check is read-only; default commits and pushes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "https://github.com/Briannguyen3106/Single-Image-Super-Resolution-for-Medical-Natural-Images.git"
AUTHOR = "Brian Nguyen"
EMAIL = "176006835+Briannguyen3106@users.noreply.github.com"
EXPECTED_MODELS = {
    "srresnet_best995k.pt": "be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664",
    "srgan_best145k.pt": "3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33",
    "srgan_face50k.pt": "9c6bdec28ae25b1e45f9f1c737ef79c2fc099fa82c16a859cb54125ecedd96ff",
}
SECRET_PATTERNS = {
    "GitHub token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,})\b",
    "AWS access ID": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "private key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "Hugging Face token": rb"\bhf_[A-Za-z0-9]{30,}\b",
}


def git(*arguments: str, capture=True, check=True, env=None, timeout=120):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *arguments], capture_output=capture,
        text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout,
    )
    if check and result.returncode:
        raise RuntimeError((result.stderr if capture else "") or
                           f"git {arguments[0]} exited with code {result.returncode}")
    return result


def normalized_remote(value: str) -> str:
    return value.rstrip("/").removesuffix(".git").lower()


def preflight():
    if git("branch", "--show-current").stdout.strip() != "main":
        raise RuntimeError("Expected branch main. Switch deliberately before publishing; no automatic branch rename.")
    remote = git("remote", "get-url", "origin", check=False)
    if remote.returncode == 0 and normalized_remote(remote.stdout.strip()) != normalized_remote(REMOTE):
        raise RuntimeError("origin points to a different repository; refusing to replace it.")
    candidates = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").stdout.split("\0")
    files = sorted({name for name in candidates if name and (ROOT / name).is_file()})
    total = 0
    for name in files:
        path = ROOT / name
        if path.is_symlink():
            raise RuntimeError(f"Review symlink before publishing: {name}")
        size = path.stat().st_size
        if size >= 100 * 1024**2:
            raise RuntimeError(f"File exceeds GitHub's ordinary Git limit: {name}")
        total += size
        content = path.read_bytes()
        for label, pattern in SECRET_PATTERNS.items():
            if re.search(pattern, content):
                raise RuntimeError(f"Possible {label} in {name}; stopped without printing the value.")
    for filename, expected in EXPECTED_MODELS.items():
        with (ROOT / "models" / filename).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Audited model hash mismatch: models/{filename}")
    result = {"files": len(files), "MiB": round(total / 1024**2, 2),
              "branch": "main", "author": AUTHOR, "email": EMAIL,
              "models_verified": len(EXPECTED_MODELS), "credential_pattern_findings": 0}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return remote.returncode != 0


def configure_transport():
    # Keep certificate verification enabled; repair the machine's broken default
    # CA path only when a real, locally installed certifi bundle is available.
    try:
        import certifi
    except ImportError:
        certifi = None
    if certifi and Path(certifi.where()).is_file():
        git("config", "--local", "http.sslBackend", "openssl")
        git("config", "--local", "http.sslCAInfo", certifi.where())
        git("config", "--local", "http.sslVerify", "true")
    manager = git("credential-manager", "--version", check=False)
    if manager.returncode == 0:
        # Scoped to this repo. Git handles credentials; this script never reads
        # tokens or sends commits through the GitHub connector/API.
        git("config", "--local", "--replace-all", "credential.helper", "")
        git("config", "--local", "--add", "credential.helper", "manager")


def publish():
    missing_origin = preflight()
    git("config", "--local", "user.name", AUTHOR)
    git("config", "--local", "user.email", EMAIL)
    if missing_origin:
        git("remote", "add", "origin", REMOTE)
    configure_transport()
    git("add", "--all")
    changed = git("diff", "--cached", "--quiet", check=False).returncode
    if changed not in (0, 1):
        raise RuntimeError("Could not inspect staged changes.")
    if changed:
        message = ("Publish runnable SRResNet, SRGAN and SRGAN-Face project\n\n"
                   "Include audited inference generators, current application, training notebooks, "
                   "evaluation records, report and MRI handoff. Keep datasets, session archives "
                   "and generated caches outside Git.\n")
        env = os.environ.copy()
        env.update(GIT_AUTHOR_NAME=AUTHOR, GIT_AUTHOR_EMAIL=EMAIL,
                   GIT_COMMITTER_NAME=AUTHOR, GIT_COMMITTER_EMAIL=EMAIL)
        with tempfile.TemporaryDirectory(prefix="sr-commit-message-") as folder:
            path = Path(folder) / "message.txt"
            path.write_text(message, encoding="utf-8")
            print("Running git commit with Brian Nguyen as author and committer...", flush=True)
            git("commit", "--file", str(path), capture=False, env=env, timeout=300)
        identity = git("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", "HEAD").stdout
        if identity.splitlines()[:4] != [AUTHOR, EMAIL, AUTHOR, EMAIL] or "Co-authored-by:" in identity:
            raise RuntimeError("Unexpected commit identity/trailer. The commit has NOT been pushed.")
    else:
        print("No new staged changes; pushing the existing main branch without rewriting commits.")
    print("GitHub may ask you to sign in. Follow Git's normal login flow.", flush=True)
    # No force push, reset, amend, skipped hooks, or disabled certificate checks.
    git("push", "-u", "origin", "main", capture=False, timeout=1800)
    head = git("rev-parse", "HEAD").stdout.strip()
    remote_rows = git("ls-remote", "--heads", "origin", "main").stdout.split()
    if not remote_rows or remote_rows[0] != head:
        raise RuntimeError("Push returned but remote main did not match local HEAD; inspect before retrying.")
    print(f"Published successfully: {REMOTE.removesuffix('.git')}\nCommit: {head}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only preflight; no Git configuration, commit or push.")
    args = parser.parse_args()
    try:
        if args.check:
            preflight()
        else:
            publish()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"STOPPED: {error}\nNo force push or automatic history rewrite was attempted.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
