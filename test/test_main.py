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
import os
from pathlib import Path

import flyte
import nibabel as nb
import numpy as np
import pytest

from mriqc_flyte.main import collect_inputs, main
from mriqc_flyte.models import anat_input_from_path

RELPATH = "sub-50137/anat/sub-50137_T1w.nii.gz"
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


@pytest.mark.baseline
@pytest.mark.pipeline
def test_main(baseline_settings):
    root = Path("data/circle-tests").resolve()
    subjects = [
        "sub-50137/anat/sub-50137_T1w.nii.gz",
        "sub-50152/anat/sub-50152_T1w.nii.gz",
    ]

    inputs = [anat_input_from_path(root, subject) for subject in subjects]

    out = flyte.run(
        main, inputs=inputs, settings=baseline_settings, output_dir="data/test_main"
    ).outputs()[0]

    assert os.path.exists(out[0].iqms.path)
    assert os.path.exists(out[0].sidecar.path)
    assert os.path.exists(out[1].iqms.path)
    assert os.path.exists(out[1].sidecar.path)
