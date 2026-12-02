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
"""Tests for ClipIntensity interface"""

import os
from pathlib import Path

import flyte
import nibabel as nb
import numpy as np
import pytest
from flyte.io import File
from utils import find_file

from mriqc_flyte.shared import clip_intensity
from mriqc_flyte.testing import TOLERANCES, assert_images_close


@pytest.mark.baseline
def test_clip_real_image():
    baseline = Path(str(os.getenv("MRIQC_FLYTE_BASELINE")))
    anatMRIQC_path = baseline / "run-1" / "work" / "mriqc_wf" / "anatMRIQC"

    in_file = find_file(
        anatMRIQC_path,
        "sub-50137_T1w_conformed.nii.gz",
    )

    out = flyte.run(clip_intensity, in_file=File.from_local_sync(in_file))

    comparison = find_file(
        anatMRIQC_path,
        "synthstrip_wf/**/pre_clip/clipped.nii.gz",
    )

    assert_images_close(out.outputs()[0].path, comparison, TOLERANCES["numpy"]["rtol"], 0.0)


def test_clip_intensity_task(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.gamma(2.0, 100.0, size=(16, 16, 16)).astype("float32")
    data[0, 0, 0] = 1e6  # one very bright voxel
    path = tmp_path / "t1w.nii.gz"
    nb.Nifti1Image(data, np.eye(4)).to_filename(path)
    out = flyte.run(clip_intensity, in_file=File.from_local_sync(str(path))).outputs()[0]
    values = nb.load(out.path).get_fdata()
    assert np.min(values) == 0
    assert np.max(values) == 255
