"""Check packaged crates offline, or release a protected GitLab tag."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tomllib
from urllib.error import HTTPError
from urllib.request import Request, urlopen

API = "https://crates.io/api/v1"
PROJECT = "kritrim-intelligence/core-libs/tati"
GITLAB = "https://gitlab.com/api/v4/projects/89932432/releases"


def inspect_archive(path):
    with tarfile.open(path) as archive:
        for member in archive:
            parts = {p.lower() for p in Path(member.name).parts}
            if parts & {".agents", ".claude", ".codex", "agents.md", "claude.md", "skill.md"}:
                raise ValueError(f"Internal file in package: {member.name}")


def check(tag):
    root = tomllib.loads(Path("Cargo.toml").read_text())
    macros = tomllib.loads(Path("tati-macros/Cargo.toml").read_text())
    version = root["package"]["version"]
    macro = macros["package"]["version"]
    if macro != version or tag != f"v{version}" or root["dependencies"]["tati-macros"]["version"] != macro:
        raise ValueError("Check tag, package version and macro dependency")
    notes = Path("CHANGELOG.md").read_text().partition(f"\n## {version}\n")[2]
    notes = ("\n" + notes).split("\n## ")[0].strip()
    if not notes:
        raise ValueError("Missing changelog entry")
    packages = [("tati-macros", macro), ("tati", version)]
    for name, number in packages:
        inspect_archive(Path(f"target/package/{name}-{number}.crate"))
    return packages, notes


def request(url, data=None, headers=None, missing_ok=False):
    body = json.dumps(data).encode() if data is not None else None
    headers = {"User-Agent": f"Tati release (https://gitlab.com/{PROJECT})",
               "Content-Type": "application/json", **(headers or {})}
    try:
        with urlopen(Request(url, body, headers), timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        if missing_ok and error.code == 404:
            return None
        raise


def publish(tag, packages, notes):
    required = {"CI_PROJECT_PATH": PROJECT, "CI_COMMIT_TAG": tag,
                "CI_COMMIT_REF_PROTECTED": "true", "CI_PIPELINE_SOURCE": "push",
                "CI_ENVIRONMENT_NAME": "release"}
    if any(os.getenv(k) != v for k, v in required.items()):
        raise RuntimeError("Requires a protected release tag in Tati's GitLab project")
    jwt = os.environ.pop("CRATES_IO_ID_TOKEN")
    auth = {"JOB-TOKEN": os.environ.pop("CI_JOB_TOKEN")}
    pending = []
    for name, version in packages:
        existing = request(f"{API}/crates/{name}/{version}", missing_ok=True)
        if existing is None:
            pending.append(name)
            continue
        archive = Path(f"target/package/{name}-{version}.crate")
        if existing["version"]["yanked"] or existing["version"]["checksum"] != hashlib.sha256(archive.read_bytes()).hexdigest():
            raise ValueError(f"{name} {version} already exists with different contents or is yanked")
    if pending:
        token = request(f"{API}/trusted_publishing/tokens", {"jwt": jwt})["token"]
        if not token:
            raise RuntimeError("Missing crates.io token")
        for name in pending:
            subprocess.run(["cargo", "publish", "--locked", "--registry", "crates-io", "-p", name],
                           env={**os.environ, "CARGO_REGISTRY_TOKEN": token}, check=True)
    if request(f"{GITLAB}/{tag}", headers=auth, missing_ok=True) is None:
        request(GITLAB, {"tag_name": tag, "name": f"Tati {tag}", "description": notes}, auth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "publish"])
    parser.add_argument("tag")
    args = parser.parse_args()
    packages, notes = check(args.tag)
    if args.action == "publish":
        publish(args.tag, packages, notes)
