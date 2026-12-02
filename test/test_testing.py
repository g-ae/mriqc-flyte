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
"""Tests for the functions in src/mriqc_flyte/testing.py"""

import json
import os
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from utils import save

from mriqc_flyte.testing import assert_images_close, dice


@pytest.fixture
def flyte_baseline_prefix():
    return os.getenv("MRIQC_FLYTE_BASELINE", "/baseline")


@pytest.fixture
def niigz_files_baseline(flyte_baseline_prefix):
    base_path = Path(flyte_baseline_prefix) / "run-1" / "work" / "mriqc_wf" / "anatMRIQC"
    return list(base_path.glob("**/*.nii.gz"))


@pytest.fixture
def iqms_json_file_run1(flyte_baseline_prefix):
    with open(f"{flyte_baseline_prefix}/run-1/out/sub-50137/anat/sub-50137_T1w.json") as f:
        file = json.load(f)

    return file


# assert_images_close
@pytest.mark.baseline
def test_assert_images_close_same_file(niigz_files_baseline):
    # find one file
    file = niigz_files_baseline[0]

    img = nb.load(file)

    assert_images_close(img, img, 1e-6, 0.05)


@pytest.mark.baseline
def test_assert_images_close_different_files(niigz_files_baseline):
    file1 = niigz_files_baseline[0]
    file2 = niigz_files_baseline[1]

    a = nb.load(file1)
    b = nb.load(file2)

    with pytest.raises(AssertionError, match="different data"):
        assert_images_close(a, b, 1e-6, 0.05)


def test_one_changed_voxel(tmp_path):
    data = np.arange(27, dtype="float32").reshape(3, 3, 3)
    a = save(tmp_path / "a.nii.gz", data)
    data[1, 1, 1] += 1
    b = save(tmp_path / "b.nii.gz", data)
    with pytest.raises(AssertionError):
        assert_images_close(a, b, rtol=1e-6, atol=0)


# dice tests
def test_dice_half(tmp_path):
    mask_a = np.zeros((4, 4, 4), dtype="uint8")
    mask_a[:2] = 1  # 32 voxels
    mask_b = np.zeros((4, 4, 4), dtype="uint8")
    mask_b[1:3] = 1  # 32 voxels, 16 of them in mask_a

    # 16 only a
    # 16 a + b
    # 16 only b

    assert dice(save(tmp_path / "a.nii.gz", mask_a), save(tmp_path / "b.nii.gz", mask_b)) == 0.5


def test_dice_multilabel(tmp_path):
    mask_a = np.zeros((4, 4, 4), dtype="uint8")
    mask_b = np.zeros((4, 4, 4), dtype="uint8")

    # a, 0-1 : 1, 32 voxels
    # b, 0   : 1, 16 voxels
    # 16 overlap -> dice = 32 / (32 + 16) = 2/3
    mask_a[:2] = 1
    mask_b[0] = 1

    # a, 2  : 2, 16 voxels
    # b, 3  : 2, 16 voxels
    # no overlap -> dice = 0 / 32 = 0
    mask_a[2] = 2
    mask_b[3] = 2

    # totals: 1: 48, 2: 32
    # weights: 1: (1/48²), 2: (1/32²), total ≃ 0,001411
    # weighted avg:
    # (2/3 * (1/48²) + 0 * (1/32²)) / 0.001411 ≃ 0.205

    assert (
        round(
            dice(
                save(tmp_path / "multi_a.nii.gz", mask_a),
                save(tmp_path / "multi_b.nii.gz", mask_b),
            ),
            3,
        )
        == 0.205
    )


def test_dice_novalues(tmp_path):
    mask = np.zeros((0,), dtype="uint8")
    file = save(tmp_path / "empty.nii.gz", mask)
    assert dice(file, file) == 1.0


def test_dice_novalues_specifiedlabel(tmp_path):
    mask = np.zeros((0,), dtype="uint8")
    file = save(tmp_path / "empty.nii.gz", mask)
    assert dice(file, file, 2) == 1.0
