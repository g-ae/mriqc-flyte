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
"""Tests for the collect_inputs function in main"""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from mriqc_flyte.main import collect_inputs


@pytest.fixture
def tiny_bids(tmp_path):
    """A BIDS dataset with one scan of each kind that MRIQC must take or leave."""
    description = {"Name": "tiny", "BIDSVersion": "1.10.0"}
    (tmp_path / "dataset_description.json").write_text(json.dumps(description))
    img = nb.Nifti1Image(np.zeros((4, 4, 4), dtype="uint8"), np.eye(4))
    for relpath in (
        "sub-01/anat/sub-01_T1w.nii.gz",
        "sub-01/anat/sub-01_T2w.nii.gz",
        "sub-01/anat/sub-01_FLAIR.nii.gz",
        "sub-01/anat/sub-01_part-phase_T1w.nii.gz",
        "sub-01/func/sub-01_task-rest_bold.nii.gz",
    ):
        (tmp_path / relpath).parent.mkdir(parents=True, exist_ok=True)
        img.to_filename(tmp_path / relpath)
    return tmp_path


def test_collect_inputs(tiny_bids):
    inputs = collect_inputs(tiny_bids)
    relpaths = [a.bids_relpath for a in inputs]
    assert len(relpaths) == 2
    relpaths.sort()
    assert "T1w" in relpaths[0]
    assert "T2w" in relpaths[1]


def test_data_circle_tests():
    """Test on dev container if ``data/circle-tests`` exists"""

    # check if folder is available
    p = Path("data") / "circle-tests"
    if not p.is_dir():
        pytest.skip("data/circle-tests not found (not on dev container)")

    # folder is available
    inputs = collect_inputs(p)
    relpaths = [a.bids_relpath for a in inputs]

    assert len(relpaths) == 4
    for path in relpaths:
        assert "T1w" in path
