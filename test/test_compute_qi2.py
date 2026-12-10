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

import numpy as np
import pytest
from utils import save

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import compute_qi2_impl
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


def test_compute_qi2_synthetic(tmp_path):
    in_file = save(tmp_path / "data.nii.gz", np.ones((3, 3, 3)))
    air_msk = save(tmp_path / "mask.nii.gz", np.ones((3, 3, 3)))
    cwd = new_workdir(tmp_path, "compute_qi2")

    out = compute_qi2_impl(in_file=in_file, hat_mask=air_msk, cwd=cwd)

    assert isinstance(out["qi2"], float)
    assert isinstance(out["plot"], str)
    assert os.path.exists(out["plot"])
    assert out["plot"].endswith(".svg")
