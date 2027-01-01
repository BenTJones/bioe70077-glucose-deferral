import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path.cwd()
EVIDENCE = ROOT / "archives/evidence_20270101T151501961232Z/Ben_Jones_experimental_evidence.zip"
SHA = "7ad64ab55cea7a4e4f9a07137b30c0e71f12acfc0dd19f43af58575f99116872"
DIRS = ("src/", "tests/", "scripts/", "configs/", "manifests/", "licences/",
        "figures/", "results/raw/", "results/processed/")
FILES = {"README.md","RESEARCH_SUMMARY.md", "NOTICE_third_party.md", "requirements-lock.txt", "requirements.txt",
         "protocol.md", "research_log.md", "constraints-rl.txt", "constraints-zoo.txt",
         "final_regression_tests.txt", "recovery_verification_regression.txt",
         ".gitignore", ".gitattributes", "LICENSE", "LICENSE.md", "LICENSE.txt",}
REQUIRED = ("README.md", "NOTICE_third_party.md", "requirements.txt", "requirements-lock.txt",
            "protocol.md", "research_log.md", "scripts/regenerate_tables.py",
            "configs/publication.json", "figures/fig02_primary_results.pdf",
            "results/processed/EXP-3/evaluation_index.json")


def require(ok, why):
    if not ok:
        raise SystemExit("STOP: " + why)


def git(folder, *args):
    return subprocess.check_output(["git", *args], cwd=folder).decode("utf-8").strip()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(repo, archive):
    print("Checking external ZIP and restoring evidence in the disposable clone", flush=True)
    require(sha(archive) == SHA, "External ZIP digest differs")
    meta = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8"))
    require(meta["sha256"] == SHA and meta["bytes"] == archive.stat().st_size, "Manifest mismatch")
    require(archive.with_suffix(".sha256").read_text().split()[0] == SHA, "Checksum mismatch")
    records = {r["path"]: r for r in meta["files"]}
    with ZipFile(archive) as z:
        require(len(records) == len(z.namelist()) == len(meta["files"]) == 1408
                and set(z.namelist()) == set(records), "Wrong external inventory")
        for n, row in records.items():
            p = repo / n
            require(n.startswith(("results/raw/", "results/checkpoints/")) and
                    p.resolve().is_relative_to(repo.resolve()) and ".." not in PurePosixPath(n).parts
                    and "\\" not in n and ":" not in n and not p.exists(), "Unsafe or duplicate path " + n)
            p.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, p.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
            require(p.stat().st_size == row["size"] and sha(p) == row["sha256"], "Restoration mismatch " + n)
    print("Verified 1,408 restored files. Archive build HEAD:", meta["head"])


def package(repo, out, rev, archive, final):
    paths = sorted(git(repo, "ls-files", "-z").rstrip("\0").split("\0"))
    chosen = [n for n in paths if n in FILES or n.startswith(DIRS)]
    (out / "excluded_tracked.txt").write_text("\n".join(sorted(set(paths)-set(chosen))), encoding="utf-8")
    for n in REQUIRED:
        require(n in chosen, "Missing tracked file " + n)
    for d in DIRS:
        count = sum(n.startswith(d) for n in chosen)
        print(d, count)
        require(count, "Missing folder " + d)
    for n in chosen:
        path = repo / n
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(repo.resolve()), n)
        require(not re.search(r"(?i)(^|/)(checkpoints|__pycache__|paper|manuscript|\.env)(/|$)|\.(zip|pt|pth|pem|key|pkl|pyc)$|(^|/)(ben_jones.*|quest\.csv|vpatient_params\.csv|sensor_params\.csv|pump_params\.csv)$", n), "Review tracked file " + n)
    readme = (repo/"README.md").read_text(encoding="utf-8")
    notice = (repo/"NOTICE_third_party.md").read_text(encoding="utf-8")
    for name, body in [("README.md", readme), ("NOTICE_third_party.md", notice)]:
        for i, line in enumerate(body.splitlines(), 1):
            if re.search(r"(?i)\[(pending|insert|verify|identify)|will be updated", line):
                print("Review", name, i, line[:130])
                require(not final, "Complete release documentation first")
    if final:
        require(SHA in readme and "I confirm that the submitted work is my own" in " ".join(readme.split()),
                "Check archive digest and authorship confirmation in README")
    filename = "Ben_Jones_supplementary.zip" if final else "REVIEW_ONLY.zip"
    staged = out / "candidate.part"
    records = {n:sha(repo/n) for n in chosen}
    with ZipFile(staged, "x", ZIP_DEFLATED) as z:
        for n in chosen:
            z.write(repo/n, n)
        for ext in [".json", ".sha256"]:
            p = archive.with_suffix(ext)
            name = "external_evidence/" + p.name
            z.write(p, name)
            records[name] = sha(p)
        z.writestr("SUBMISSION.json", json.dumps(dict(commit=rev, external_sha256=SHA, files=records), indent=2))
    with ZipFile(staged) as z:
        require(set(z.namelist()) == set(records) | {"SUBMISSION.json"}, "ZIP inventory mismatch")
        require(json.loads(z.read("SUBMISSION.json"))["files"] == records, "Internal manifest mismatch")
        for n, value in records.items():
            with z.open(n) as src:
                require(hashlib.file_digest(src, "sha256").hexdigest() == value, n)
    (out/"included.txt").write_text("\n".join(records), encoding="utf-8")
    return staged, out / filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Use a fresh anonymous GitHub clone of main")
    parser.add_argument("--archive", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=ROOT.parent/"submission_checks")
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 11), "Use Python 3.11")
    require(not git(ROOT, "rev-parse", "--show-prefix"), "Run from repository root")
    rev = git(ROOT, "rev-parse", "HEAD")
    print("Checking", rev)
    if args.final:
        require(not git(ROOT, "status", "--porcelain"), "Working tree has changes")
    require(args.output.resolve() != ROOT and not args.output.resolve().is_relative_to(ROOT), "Output must be outside repository")
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=rev[:8]+"-", dir=args.output)).resolve()
    print("Report directory:", out, flush=True)
    archive = args.archive.resolve()
    for suffix in (".zip",".json",".sha256"):
        require(archive.with_suffix(suffix).is_file(), "Missing " + str(archive.with_suffix(suffix)))
    with tempfile.TemporaryDirectory(prefix="rl-") as tmp:
        repo = Path(tmp)/"r"
        source = "https://github.com/BenTJones/bioe70077-glucose-deferral.git" if args.final else str(ROOT)
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        subprocess.run(["git","-c","credential.helper=","-c","http.extraHeader=","clone","--no-local",
                        "--branch","main",source,str(repo)],check=True, env=env)
        require(git(repo,"rev-parse","HEAD")==rev and not git(repo,"status","--porcelain"), "Clone differs from HEAD")
        staged, dest = package(repo,out,rev,archive,args.final)
        restore(repo,archive)
        venv = Path(tmp)/"v"
        python = venv/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        def run(label, cmd):
            print("Running",label,flush=True)
            log = out/(label+".txt")
            with log.open("wb") as stream:
                result = subprocess.run(cmd,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                print(log.read_text(errors="replace")[-1400:])
                raise SystemExit("STOP: see "+str(log))
        run("venv",[sys.executable,"-m","venv",str(venv)])
        run("install",[python,"-m","pip","install","-r","requirements.txt"])
        run("dependencies",[python,"-m","pip","check"])
        run("tests",[python,"-m","unittest","discover","-s","tests","-v"])
        tests=(out/"tests.txt").read_text(errors="replace")
        print(tests[-180:])
        require(re.search(r"Ran (\d+) tests?",tests) and int(re.search(r"Ran (\d+) tests?",tests)[1])>=407,"Check test count")
        with (out/"tables.tex").open("wb") as f, (out/"table_checks.txt").open("wb") as err:
            subprocess.run([python,"scripts/regenerate_tables.py"],stdout=f,stderr=err,cwd=repo,check=True)
        require((out/"tables.tex").read_bytes().count(b"\\begin{table*}")==4,"Expected four manuscript tables")
        for name in ("check_main_checkpoints","check_figure_files","audit_final_evidence","plot_primary_results"):
            run(name,[python,"-m","scripts."+name])
        (out/"changes_after_checks.txt").write_text(git(repo,"status","--short"),encoding="utf-8")
    staged.rename(dest)
    print("Verified package:", dest, dest.stat().st_size, "bytes")
    print("Package SHA-256:",sha(dest))


if __name__ == "__main__":
    main()