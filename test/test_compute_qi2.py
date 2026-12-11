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
"""Tests for the ComputeQI2 node"""

import os

import flyte
import numpy as np
import pytest
from flyte.io import File
from utils import save

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import compute_qi2, compute_qi2_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node


@pytest.mark.baseline
def test_compute_qi2(tmp_path):
    baseline = baseline_node("run-1", "ComputeIQMs", "ComputeQI2")
    inputs = baseline["inputs"]

    in_file = inputs["in_file"]
    air_msk = inputs["air_msk"]
    cwd = new_workdir(tmp_path, "compute_qi2")

    out = compute_qi2_impl(in_file=in_file, hat_mask=air_msk, cwd=cwd)

    assert baseline["outputs"]["qi2"] == pytest.approx(out["qi2"], abs=TOLERANCES["qi2"]["abs"])


def _synthetic(folder):
    """A bright cube in a 30-voxel image, with positive noise in the background around it.

    About 24,000 background voxels, all non-zero: enough for ``art_qi2`` to fit them.
    """
    shape = (30, 30, 30)
    head = np.zeros(shape, dtype=bool)
    head[8:22, 8:22, 8:22] = True
    data = np.abs(np.random.default_rng(0).normal(0, 10, shape))
    data[head] = 1000
    in_file = save(folder / "data.nii.gz", data)
    hat_mask = save(folder / "hat.nii.gz", (~head).astype("uint8"))
    return in_file, hat_mask


def test_compute_qi2_task(tmp_path):
    """The task on a synthetic image: no program and no baseline, so CI runs it."""
    in_file, hat_mask = _synthetic(tmp_path)
    out = flyte.run(
        compute_qi2,
        in_file=File.from_local_sync(in_file),
        hat_mask=File.from_local_sync(hat_mask),
    ).outputs()[0]

    # The same value as the _impl's: the task passes each file to its own input
    impl = compute_qi2_impl(in_file=in_file, hat_mask=hat_mask, cwd=new_workdir(tmp_path, "impl"))
    assert out.qi2 > 0
    assert out.qi2 == impl["qi2"]
    assert os.path.basename(out.plot.path) == "qi2_plot.svg"


def test_compute_qi2_empty_background(tmp_path):
    """Under 1000 non-zero background voxels: QI2 is 0, and the plot is MRIQC's placeholder."""
    in_file = save(tmp_path / "data.nii.gz", np.ones((3, 3, 3)))
    air_msk = save(tmp_path / "mask.nii.gz", np.ones((3, 3, 3)))
    cwd = new_workdir(tmp_path, "compute_qi2")

    out = compute_qi2_impl(in_file=in_file, hat_mask=air_msk, cwd=cwd)

    assert out["qi2"] == 0.0
    assert os.path.basename(out["plot"]) == "error.svg"
