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
"""Tests for the conform implementation."""

import flyte
import nibabel as nb
import numpy as np
import pytest
from flyte.io import File

from mriqc_flyte.anat import conform, conform_impl
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node


@pytest.mark.baseline
def test_conform(tmp_path):
    node = baseline_node("run-1", "anatMRIQC", "conform")
    out = conform_impl(node["inputs"]["in_file"], tmp_path)
    rtol = TOLERANCES["numpy"]["rtol"]
    assert_images_close(node["outputs"]["out_file"], out, rtol=rtol, atol=0)
    # get_fdata() hides the data type: check it apart (check_dtype=False keeps the input's)
    assert nb.load(out).get_data_dtype() == nb.load(node["inputs"]["in_file"]).get_data_dtype()


def test_conform_task(tmp_path):
    data = np.arange(4 * 5 * 6, dtype="int16").reshape(4, 5, 6, 1)  # a 4th axis of size 1
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])  # LAS, like the test T1w: x runs right to left
    path = tmp_path / "sub-01_T1w.nii.gz"
    nb.Nifti1Image(data, affine).to_filename(path)
    out = flyte.run(conform, in_file=File.from_local_sync(str(path))).outputs()[0]
    img = nb.load(out.path)
    assert img.shape == (4, 5, 6)
    assert nb.aff2axcodes(img.affine) == ("R", "A", "S")
    assert img.get_data_dtype() == np.int16  # check_dtype=False keeps it
    # The same voxels, with x flipped
    np.testing.assert_array_equal(np.asanyarray(img.dataobj), data[::-1, :, :, 0])
