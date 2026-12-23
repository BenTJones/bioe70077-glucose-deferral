import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "RL-HANDOVER-BUNDLE.zip"

DIRECTORIES = [
    "src",
    "scripts",
    "configs",
    "tests",
    "manifests",
    "results/processed",
]

ROOT_FILES = [
    "README.md",
    "research_log.md",
    "protocol.md",
    "requirements.txt",
    "requirements-lock.txt",
    "pyproject.toml",
    "LICENSE",
    "LICENSE.md",
    ".gitignore",
    "final_regression_tests.txt",
]

EXCLUDED_PARTS = {
    "__pycache__",
    ".git",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".zip",
    ".pt",
    ".pth",
    ".pkl",
    ".npy",
    ".npz",
    ".parquet",
}

MAX_FILE_BYTES = 10 * 1024 * 1024


def digest(path):

    result = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            result.update(chunk)

    return result.hexdigest()


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def main():

    candidates = set()

    for directory in DIRECTORIES:

        path = ROOT / directory

        if path.is_dir():

            candidates.update(
                p for p in path.rglob("*")
                if p.is_file()
            )

    for filename in ROOT_FILES:

        path = ROOT / filename

        if path.is_file():

            candidates.add(path)

    files = []
    excluded = []

    for path in sorted(candidates):

        relative = path.relative_to(ROOT)

        if any(
            part in EXCLUDED_PARTS
            for part in relative.parts
        ):
            continue

        if path.is_symlink():
            continue

        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue

        if path.name.lower().startswith(".env"):
            continue

        if path.stat().st_size > MAX_FILE_BYTES:

            excluded.append({
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "reason": "size_limit",
            })

            continue

        files.append(path)

    manifest = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "git_log": git(
            "log", "-30", "--oneline"
        ),
        "purpose": (
            "Compact analysis and writing handover; "
            "not the full reproducibility archive"
        ),
        "files": [],
        "excluded_large_files": excluded,
        "missing_root_files": [
            name for name in ROOT_FILES
            if not (ROOT / name).is_file()
        ],
    }

    with zipfile.ZipFile(
        OUTPUT,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:

        for path in files:

            relative = path.relative_to(
                ROOT
            ).as_posix()

            archive.write(path, relative)

            manifest["files"].append({
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            })

        archive.writestr(
            "HANDOVER_MANIFEST.json",
            json.dumps(manifest, indent=2),
        )

    with zipfile.ZipFile(OUTPUT) as archive:

        invalid = archive.testzip()

        if invalid is not None:

            raise RuntimeError(
                f"Corrupt archive member: {invalid}"
            )

    print("Files included:", len(files))
    print("Large files excluded:", len(excluded))

    print(
        "Archive size (MiB):",
        round(
            OUTPUT.stat().st_size / 1024**2,
            2,
        ),
    )

    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()