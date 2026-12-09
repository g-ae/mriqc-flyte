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

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from utils import save, save_json

from mriqc_flyte.testing import (
    assert_images_close,
    assert_iqm_files_equal,
    compare_affines,
    compare_iqms,
    dice,
    mean_dice,
)


def test_identical_images(tmp_path):
    data = np.arange(27, dtype="float32").reshape(3, 3, 3)
    a = save(tmp_path / "a.nii.gz", data)
    b = save(tmp_path / "b.nii.gz", data)
    assert_images_close(a, b, rtol=1e-6, atol=0)


def test_shifted_affine(tmp_path):
    data = np.arange(27, dtype="float32").reshape(3, 3, 3)
    shifted = np.eye(4)
    shifted[0, 3] = 1  # A shift of 1 mm along x
    a = save(tmp_path / "a.nii.gz", data)
    b = save(tmp_path / "b.nii.gz", data, shifted)
    with pytest.raises(AssertionError, match="affine"):
        assert_images_close(a, b, rtol=0, atol=10)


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

    a = save(tmp_path / "multi_a.nii.gz", mask_a)
    b = save(tmp_path / "multi_b.nii.gz", mask_b)
    assert dice(a, b, label=1) == pytest.approx(2 / 3)
    assert dice(a, b, label=2) == 0
    assert mean_dice(a, b) == pytest.approx(1 / 3)
    assert mean_dice(a, b, weighted=True) == pytest.approx(0.205, abs=1e-3)


def test_dice_empty(tmp_path):
    file = save(tmp_path / "empty.nii.gz", np.zeros((4, 4, 4), dtype="uint8"))
    assert dice(file, file) == 1.0
    assert dice(file, file, label=2) == 1.0


# iqms
def test_compare_iqms(tmp_path):
    expected = tmp_path / "a+iqms.parquet"
    pd.DataFrame([{"cjv": 0.5, "qi_1": 0.0, "size_x": 256}]).to_parquet(expected)
    diff = compare_iqms(expected, {"cjv": 0.55, "qi_1": 0.01, "size_x": 256})
    assert diff["cjv"] == pytest.approx(0.1)
    assert diff["qi_1"] == pytest.approx(0.01)
    assert diff["size_x"] == 0


def test_assert_iqms_equal(tmp_path):
    iqms = tmp_path / "a+iqms.parquet"
    pd.DataFrame([{"cjv": 0.5, "qi_1": 0.0, "size_x": 256}]).to_parquet(iqms)

    sidecar = {"test": "hello"}
    sidecar_path = save_json(tmp_path / "a+iqms.json", sidecar)

    assert_iqm_files_equal(iqms, sidecar_path, iqms, sidecar_path)


def test_assert_iqms_equal_different_iqms(tmp_path):
    iqms = tmp_path / "a+iqms.parquet"
    pd.DataFrame([{"cjv": 0.5, "qi_1": 0.0, "size_x": 256}]).to_parquet(iqms)

    iqms2 = tmp_path / "b+iqms.parquet"
    pd.DataFrame([{"cjv": 0.5, "qi_1": 0.0, "size_x": 999}]).to_parquet(iqms2)

    sidecar = {"test": "hello"}
    sidecar_path = save_json(tmp_path / "a+iqms.json", sidecar)

    with pytest.raises(AssertionError, match="size_x"):
        assert_iqm_files_equal(iqms2, sidecar_path, iqms, sidecar_path)


def test_assert_iqms_equal_different_sidecar(tmp_path):
    iqms = tmp_path / "a+iqms.parquet"
    pd.DataFrame([{"cjv": 0.5, "qi_1": 0.0, "size_x": 256}]).to_parquet(iqms)

    expected_sidecar = {"test": "????"}
    sidecar = {"test": "hello"}

    with pytest.raises(AssertionError):
        assert_iqm_files_equal(
            iqms,
            save_json(tmp_path / "data+iqms.json", expected_sidecar),
            iqms,
            save_json(tmp_path / "data_diff+iqms.json", sidecar),
        )


def test_assert_iqms_equal_int_as_float(tmp_path):
    expected = tmp_path / "a+iqms.parquet"
    pd.DataFrame([{"size_x": 256}]).to_parquet(expected)
    iqms = tmp_path / "b+iqms.parquet"
    pd.DataFrame([{"size_x": 256.0}]).to_parquet(iqms)
    sidecar = save_json(tmp_path / "a+iqms.json", {"test": "hello"})

    with pytest.raises(AssertionError, match="dtype"):
        assert_iqm_files_equal(expected, sidecar, iqms, sidecar)


def write_affine(path, matrix):
    """Write ``matrix`` as an ITK text transform (6 significant digits: about 1e-6)."""
    from nitransforms.linear import Affine

    Affine(matrix).to_filename(str(path), fmt="itk")
    return str(path)


def test_compare_affines_shift(tmp_path):
    ref = tmp_path / "ref.nii.gz"  # a 10-voxel cube of 1 mm voxels
    nb.Nifti1Image(np.zeros((10, 10, 10)), np.eye(4)).to_filename(ref)
    identity = write_affine(tmp_path / "identity.tfm", np.eye(4))
    shift = np.eye(4)
    shift[0, 3] = 1.0  # 1 mm along x
    shifted = write_affine(tmp_path / "shift.tfm", shift)
    displacement, angle = compare_affines(identity, shifted, ref)
    assert displacement == pytest.approx(1, rel=1e-6)
    assert angle == pytest.approx(0, abs=1e-6)


def test_compare_affines_same_rotation_scaling(tmp_path):
    ref = tmp_path / "ref.nii.gz"  # the same cube
    nb.Nifti1Image(np.zeros((10, 10, 10)), np.eye(4)).to_filename(ref)
    identity = write_affine(tmp_path / "identity.tfm", np.eye(4))
    assert compare_affines(identity, identity, ref) == (0.0, 0.0)

    # 1 degree about z. The file keeps 6 significant digits, hence rel=1e-5
    c, s = np.cos(np.radians(1)), np.sin(np.radians(1))
    rotation = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    _, angle = compare_affines(identity, write_affine(tmp_path / "rot.tfm", rotation), ref)
    assert angle == pytest.approx(1, rel=1e-5)

    # Shrinking by 1% moves the far corner (9, 9, 9) by 1% of its distance, and is no rotation.
    # Read from the trace without the polar decomposition, it would be about 10 degrees.
    scaled = write_affine(tmp_path / "scaled.tfm", np.diag([0.99, 0.99, 0.99, 1]))
    displacement, angle = compare_affines(identity, scaled, ref)
    assert displacement == pytest.approx(0.01 * np.sqrt(3 * 81), rel=1e-5)
    assert angle == pytest.approx(0, abs=1e-6)
