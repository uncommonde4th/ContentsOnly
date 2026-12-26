"""Validate release metadata and prepare only verified native assets for a draft."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tomllib

VERSION = re.compile(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}((?:a|b|rc)(?:0|[1-9]\d*))?", re.ASCII)
SOURCE_TYPES = {".py", ".md", ".txt", ".yml", ".sh", ".iss", ".spec"}
SOURCE_FILES = {
    ".gitignore", "MANIFEST.in", "pyproject.toml", "src/contentsonly/py.typed",
    "tests/variants_44ac70e.json",
}


def check_version(version: str, tag: str) -> bool:
    """Accept only exact canonical vX.Y.Z tags with optional alpha, beta or RC."""
    match = VERSION.fullmatch(version)
    if not match or tag != f"v{version}":
        raise ValueError("Expected vX.Y.Z[aN|bN|rcN] matching project.version exactly")
    return bool(match[1])


def allowed_source(entry: bytes) -> bool:
    """Check a git ls-tree record, including files outside the sparse checkout."""
    meta, name = entry.split(b"\t", 1)
    path = PurePosixPath(name.decode("utf-8"))
    if meta.split()[0] not in {b"100644", b"100755"}:
        return False
    if str(path) in SOURCE_FILES:
        return True
    if path.parts[:2] == (".github", "workflows"):
        return len(path.parts) == 3 and path.suffix == ".yml"
    if len(path.parts) > 1 and path.parts[0] not in {"docs", "installer", "src", "tests", "tools"}:
        return False
    return path.suffix in SOURCE_TYPES and not any(p.startswith(".") for p in path.parts)


def preflight(version: str) -> None:
    dry = os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch"
    tag = f"v{version}" if dry else os.environ["GITHUB_REF_NAME"]
    prerelease = check_version(version, tag)
    tree = subprocess.check_output(["git", "ls-tree", "-rz", "HEAD"])
    blocked = sum(not allowed_source(entry) for entry in tree.split(b"\0") if entry)
    if blocked:
        message = f"Source archive contains {blocked} unapproved entries. Review git ls-tree -r HEAD."
        if not dry:
            raise ValueError(message)
        print(f"::warning::{message} A tag release would be blocked.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"version={version}", f"prerelease={str(prerelease).lower()}", sep="\n", file=output)


def prepare(version: str, incoming: Path, output: Path) -> None:
    """Match both platform builds to the package and verify each checksum."""
    check_version(version, f"v{version}")
    assets = {}
    for platform, extension in (("linux", ".tar.gz"), ("windows", ".zip")):
        folder = incoming / f"ContentsOnly-{platform}-x86_64-runtime-only"
        archive = folder / f"ContentsOnly-{version}-{platform}-x86_64{extension}"
        checksum = folder / (archive.name + ".sha256")
        if set(folder.iterdir()) != {archive, checksum} or any(
            p.is_symlink() or not p.is_file() for p in (archive, checksum)
        ):
            raise ValueError(f"Unexpected {platform} artifact contents")
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum.read_text(encoding="ascii") != f"{digest}  {archive.name}\n":
            raise ValueError(f"Invalid {platform} checksum")
        assets[archive] = digest

    output.mkdir()
    with (output / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as sums:
        for archive, digest in assets.items():
            shutil.copyfile(archive, output / archive.name)
            print(f"{digest}  {archive.name}", file=sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "prepare"])
    args = parser.parse_args()
    with open("pyproject.toml", "rb") as project:
        version = tomllib.load(project)["project"]["version"]
    if args.command == "preflight":
        preflight(version)
    else:
        prepare(version, Path("incoming"), Path("release"))
