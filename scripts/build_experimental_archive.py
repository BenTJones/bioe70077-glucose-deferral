import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile


def git(*args):
    return subprocess.check_output(["git", *args])


def category(name):
    if re.fullmatch(r"results/checkpoints/EXP-R/20261205T173151765392Z/seed_(101|201|301)/ppo/Pendulum-v1_1/([0-3]\.monitor\.csv|Pendulum-v1\.zip|Pendulum-v1/(args|config)\.yml)", name):
        return "benchmark"
    if name.startswith("results/raw/"):
        leaf = name.split("/")[-1]
        if leaf in ("steps.csv", "steps.csv.gz", "initial_model.zip", "final_model.zip"):
            return leaf
        if re.fullmatch(r"ppo_\d+_steps\.zip", leaf):
            return "intermediate"
    raise ValueError("Unexpected ignored file. Review before packaging: " + name)


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if git("rev-parse", "--show-prefix").strip():
        raise SystemExit("Run from repository root")
    raw = git("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", "results")
    names = sorted(n.decode("utf-8") for n in raw.split(b"\0") if n)
    counts = Counter(category(n) for n in names)
    print("Ignored files:", len(names), dict(counts))
    expected = Counter({"steps.csv":43, "steps.csv.gz":59, "initial_model.zip":67,
                        "final_model.zip":67, "benchmark":21, "intermediate":1151})
    if counts != expected:
        raise SystemExit("Inventory differs from 1 January snapshot. Check the file list.")
    for n in names:
        p = Path(n)
        if not p.is_file() or p.is_symlink() or p.resolve() != Path.cwd().resolve() / n:
            raise SystemExit("Unexpected path: " + n)
    print("Source MiB:", round(sum(Path(n).stat().st_size for n in names)/2**20, 2))
    if not args.build:
        print("Inventory passed. No files written.")
        return
    folder = Path("archives") / datetime.now(timezone.utc).strftime("evidence_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    out = folder / "Ben_Jones_experimental_evidence.zip"
    records = []
    with zipfile.ZipFile(out, "x", allowZip64=True) as z:
        for i, n in enumerate(names, 1):
            with open(n, "rb") as src:
                value = digest(src)
            records.append(dict(path=n, size=Path(n).stat().st_size, sha256=value))
            method = zipfile.ZIP_STORED if n.endswith((".gz", ".zip")) else zipfile.ZIP_DEFLATED
            z.write(n, n, compress_type=method)
            if i % 200 == 0:
                print("Packed", i, flush=True)
    print("Verifying all archived files...")
    with zipfile.ZipFile(out) as z:
        if z.namelist() != names:
            raise RuntimeError("Wrong archive member list")
        for entry in records:
            with z.open(entry["path"]) as stream:
                if digest(stream) != entry["sha256"] or z.getinfo(entry["path"]).file_size != entry["size"]:
                    raise RuntimeError(entry["path"])
    with out.open("rb") as stream:
        checksum = digest(stream)
    manifest = dict(head=git("rev-parse","HEAD").decode().strip(), archive=out.name,
                    bytes=out.stat().st_size, sha256=checksum, files=records)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    out.with_suffix(".sha256").write_text(checksum+"  "+out.name+"\n", encoding="ascii")
    print("Verified", len(records), "files in", out)
    print("Archive bytes:", out.stat().st_size)
    print("SHA-256:", checksum)


if __name__ == "__main__":
    main()