# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Tests for the functions in the main.py file"""

import json
from pathlib import Path

import flyte
import nibabel as nb
import numpy as np
import pytest
from flyte.io import File

from mriqc_flyte.main import collect_inputs, iqm_relpaths, main
from mriqc_flyte.models import AnatQC, IQMFiles, anat_input_from_path

# What MRIQC takes from the dataset below, in the order collect_inputs() returns it
TAKEN = [
    "sub-01/anat/sub-01_T1w.nii.gz",
    "sub-01/anat/sub-01_T2w.nii.gz",
    "sub-02/ses-1/anat/sub-02_ses-1_T1w.nii",
    "sub-02/ses-1/anat/sub-02_ses-1_part-mag_T2w.nii.gz",
    "sub-03/anat/sub-03_desc-defaced_T1w.nii.gz",  # not valid BIDS, but MRIQC takes it
]
# What it leaves: FLAIR, a phase image, a functional scan, and a folder BIDS tools skip
LEFT = [
    "sub-01/anat/sub-01_FLAIR.nii.gz",
    "sub-01/anat/sub-01_part-phase_T1w.nii.gz",
    "sub-01/func/sub-01_task-rest_bold.nii.gz",
    "sourcedata/sub-01/anat/sub-01_T1w.nii.gz",
]


@pytest.fixture
def tiny_bids(tmp_path):
    """A BIDS dataset with one scan of each kind that MRIQC must take or leave."""
    description = {"Name": "tiny", "BIDSVersion": "1.10.0"}
    (tmp_path / "dataset_description.json").write_text(json.dumps(description))
    img = nb.Nifti1Image(np.zeros((4, 4, 4), dtype="uint8"), np.eye(4))
    for relpath in TAKEN + LEFT:
        (tmp_path / relpath).parent.mkdir(parents=True, exist_ok=True)
        img.to_filename(tmp_path / relpath)
    return tmp_path


def test_collect_inputs(tiny_bids):
    inputs = collect_inputs(tiny_bids)
    # Relative to the dataset's root: later tasks name the IQM files from this path
    assert [a.bids_relpath for a in inputs] == TAKEN
    assert [a.modality for a in inputs] == ["T1w", "T2w", "T1w", "T2w", "T1w"]


def test_data_circle_tests():
    """Test on dev container if ``data/circle-tests`` exists"""

    # check if folder is available
    p = Path("data") / "circle-tests"
    if not p.is_dir():
        pytest.skip("data/circle-tests not found (not on dev container)")

    # folder is available
    inputs = collect_inputs(p)

    assert [a.bids_relpath for a in inputs] == [
        "sub-50137/anat/sub-50137_T1w.nii.gz",
        "sub-50152/anat/sub-50152_T1w.nii.gz",
        "sub-50785/anat/sub-50785_T1w.nii.gz",
        "sub-51187/anat/sub-51187_T1w.nii.gz",
    ]


@pytest.mark.parametrize(
    ("bids_relpath", "stem"),
    [
        ("sub-01/anat/sub-01_T1w.nii.gz", "sub-01/anat/sub-01_T1w"),
        (
            "sub-02/ses-1/anat/sub-02_ses-1_T1w.nii",
            "sub-02/ses-1/anat/sub-02_ses-1_T1w",
        ),
    ],
)
def test_iqm_relpaths(bids_relpath, stem):
    """MRIQC replaces the whole extension, ``.nii.gz`` or ``.nii``."""
    assert iqm_relpaths(bids_relpath) == (f"{stem}+iqms.parquet", f"{stem}+iqms.json")


def test_main_copies(tmp_path, monkeypatch, baseline_settings):
    """``main`` copies each scan's two files to where MRIQC writes them.

    A stand-in replaces ``anat_qc``, so this runs on GitHub Actions. Each file holds its scan's
    path, so a copy that lands on another scan's file shows.
    """
    root = tmp_path / "bids"
    root.mkdir()
    description = {"Name": "tiny", "BIDSVersion": "1.10.0"}
    (root / "dataset_description.json").write_text(json.dumps(description))
    relpaths = [
        "sub-01/anat/sub-01_T1w.nii.gz",
        "sub-02/ses-1/anat/sub-02_ses-1_T1w.nii",
        "sub-02/ses-1/anat/sub-02_ses-1_T2w.nii",
    ]
    img = nb.Nifti1Image(np.zeros((4, 4, 4), dtype="uint8"), np.eye(4))
    for relpath in relpaths:
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        img.to_filename(root / relpath)

    async def stand_in(anat, settings):
        work = tmp_path / "work" / anat.bids_relpath
        work.mkdir(parents=True)
        (work / "table").write_text(f"{anat.bids_relpath} table")
        (work / "sidecar").write_text(f"{anat.bids_relpath} sidecar")
        (work / "html_report").write_text(f"{anat.bids_relpath} html_report")
        return AnatQC(
            iqms=IQMFiles(
                iqms=File.from_local_sync(str(work / "table")),
                sidecar=File.from_local_sync(str(work / "sidecar")),
            ),
            reportlets=[],
            html_report=File.from_local_sync(str(work / "html_report")),
        )

    monkeypatch.setattr("mriqc_flyte.main.anat_qc", stand_in)
    inputs = [anat_input_from_path(root, relpath) for relpath in relpaths]
    flyte.run(
        main,
        inputs=inputs,
        settings=baseline_settings,
        output_dir=str(tmp_path / "out"),
    )

    for relpath in relpaths:
        stem = tmp_path / "out" / relpath.split(".")[0]
        assert Path(f"{stem}+iqms.parquet").read_text() == f"{relpath} table"
        assert Path(f"{stem}+iqms.json").read_text() == f"{relpath} sidecar"


@pytest.mark.binaries
@pytest.mark.pipeline
def test_main(baseline_settings, tmp_path):
    """Two scans of ``data/circle-tests``: their four IQM files land where MRIQC writes them."""
    root = Path("data/circle-tests").resolve()
    if not root.is_dir():
        pytest.skip("data/circle-tests not found")
    inputs = collect_inputs(root)[:2]

    flyte.run(main, inputs=inputs, settings=baseline_settings, output_dir=str(tmp_path))

    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()) == [
        "sub-50137/anat/sub-50137_T1w+iqms.json",
        "sub-50137/anat/sub-50137_T1w+iqms.parquet",
        "sub-50152/anat/sub-50152_T1w+iqms.json",
        "sub-50152/anat/sub-50152_T1w+iqms.parquet",
    ]
