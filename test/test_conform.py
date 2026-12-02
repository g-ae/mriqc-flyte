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


def test_conform_task(tmp_path):
    data = np.arange(4 * 5 * 6, dtype="int16").reshape(4, 5, 6, 1)  # a 4th axis of size 1
    path = tmp_path / "sub-01_T1w.nii.gz"
    nb.Nifti1Image(data, np.eye(4)).to_filename(path)
    out = flyte.run(conform, in_file=File.from_local_sync(str(path))).outputs()[0]
    assert nb.load(out.path).shape == (4, 5, 6)
