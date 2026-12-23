"""Shared utilities for publication figures and tables."""

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.verify_recovery_mechanisms import (
    ROOT,
    load_json,
    sha256,
)


CONFIG_PATH = ROOT / "configs/publication.json"

MANIFEST_PATH = (
    ROOT
    / "results/processed/PUBLICATION/manifests"
    / "20261221T193932595533Z"
    / "publication_sources.json"
)

EXPECTED_MANIFEST_SHA256 = (
    "5270f0f923941202dd071d31863b4af2aa5bbe4c09b50f449e9c7672d91b7efb"
)


def check(condition, message):

    if not condition:
        raise RuntimeError(message)


def relative(path):

    return path.relative_to(ROOT).as_posix()


def git_output(*arguments):

    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
    ).strip()


def load_publication():

    actual = sha256(MANIFEST_PATH)

    check(
        actual == EXPECTED_MANIFEST_SHA256,
        "Publication source manifest has changed",
    )

    manifest = load_json(MANIFEST_PATH)

    check(
        sha256(CONFIG_PATH)
        == manifest["publication_config_sha256"],
        "Publication configuration has changed",
    )

    config = load_json(CONFIG_PATH)

    check(
        config["experiment_id"]
        == manifest["experiment_id"],
        "Publication experiment ID mismatch",
    )

    print("Publication manifest verified")
    print("Publication configuration verified")

    return config, manifest


def verified_source(
    config,
    manifest,
    source,
    filename,
):

    directory = ROOT / config["sources"][source]

    path = directory / filename

    records = manifest["directories"][source]["files"]

    matches = [
        record
        for record in records
        if record["path"] == relative(path)
    ]

    check(
        len(matches) == 1,
        f"Unregistered or duplicate source: {path}",
    )

    record = matches[0]

    check(
        path.is_file(),
        f"Missing publication source: {path}",
    )

    check(
        path.stat().st_size == record["bytes"],
        f"File size mismatch: {path}",
    )

    check(
        sha256(path) == record["sha256"],
        f"Source hash mismatch: {path}",
    )

    print(f"  Verified: {relative(path)}")

    return path


def read_source_csv(
    config,
    manifest,
    source,
    filename,
):

    path = verified_source(
        config,
        manifest,
        source,
        filename,
    )

    frame = pd.read_csv(path)

    check(
        not frame.empty,
        f"Empty publication source: {path}",
    )

    return frame, path


def configure_style(config):

    style = config["figure_style"]
    colours = style["colours"]

    plt.rcParams.update(
        {
            "font.family": style["font_family"],
            "font.size": style["font_size"],
            "axes.labelsize": style["axis_label_size"],
            "axes.titlesize": style["panel_title_size"],
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelcolor": colours["black"],
            "axes.edgecolor": colours["grey"],
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.labelsize": style["font_size"],
            "ytick.labelsize": style["font_size"],
            "xtick.color": colours["black"],
            "ytick.color": colours["black"],
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.fontsize": style["legend_size"],
            "legend.frameon": False,
            "text.color": colours["black"],
            "grid.color": colours["light_grey"],
            "grid.linewidth": 0.5,
            "grid.alpha": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "svg.hashsalt": "BIOE70077",
            "axes.unicode_minus": True,
        }
    )


def export_figure(
    figure,
    name,
    config,
    inputs,
    script_path,
):

    style = config["figure_style"]

    output = ROOT / config["output"]["figures"]

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    hashes = {}

    for extension in style["formats"]:

        path = output / f"{name}.{extension}"

        options = {
            "dpi": style["png_dpi"],
            "facecolor": "white",
        }

        if extension == "pdf":

            options["metadata"] = {
                "CreationDate": None,
                "ModDate": None,
            }

        elif extension == "svg":

            options["metadata"] = {
                "Date": None,
            }

        figure.savefig(
            path,
            **options,
        )

        hashes[path.name] = sha256(path)

        print(f"  Saved: {relative(path)}")

    provenance = {
        "figure": name,
        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": git_output(
            "rev-parse",
            "HEAD",
        ),
        "git_status": git_output(
            "status",
            "--short",
        ),
        "source_manifest": relative(
            MANIFEST_PATH
        ),
        "source_manifest_sha256": sha256(
            MANIFEST_PATH
        ),
        "configuration_sha256": sha256(
            CONFIG_PATH
        ),
        "plot_script": relative(
            script_path
        ),
        "plot_script_sha256": sha256(
            script_path
        ),
        "utilities_sha256": sha256(
            Path(__file__).resolve()
        ),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": matplotlib.__version__,
        "input_sha256": {
            relative(path): sha256(path)
            for path in inputs
        },
        "output_sha256": hashes,
    }

    provenance_path = (
        output / f"{name}_provenance.json"
    )

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=4,
        ),
        encoding="utf-8",
    )

    print(
        f"  Saved: {relative(provenance_path)}"
    )

    plt.close(figure)

    return provenance