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
"""Tests for the afni smoothness estimation (``estimate_fwhm``) of ``ComputeIQMs`` workflow"""

import numpy as np
import pytest
from utils import save

from mriqc_flyte import shared
from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.shared import estimate_fwhm_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node


@pytest.mark.baseline
@pytest.mark.binaries
def test_estimate_fwhm(tmp_path):
    baseline = baseline_node("run-1", "ComputeIQMs", "smoothness")
    inputs = baseline["inputs"]

    in_file = inputs["in_file"]
    mask = inputs["mask"]
    cwd = new_workdir(tmp_path, "estimate_fwhm")

    out = estimate_fwhm_impl(in_file, mask, cwd)

    assert len(out) == 4
    np.testing.assert_allclose(out, baseline["outputs"]["fwhm"], rtol=TOLERANCES["fwhm"]["rtol"])


def test_estimate_fwhm_cmdline(tmp_path, monkeypatch):
    """The interface the port runs passes -ShowMeClassicFWHM; without it, AFNI prints zeros."""
    seen = {}

    def run_interface(interface, cwd, **inputs):
        for name, value in inputs.items():
            setattr(interface.inputs, name, value)
        seen["cmdline"] = interface.cmdline
        return {"fwhm": (1.0, 2.0, 3.0, 2.5)}

    monkeypatch.setattr(shared, "run_interface", run_interface)
    in_file = save(tmp_path / "data.nii.gz", np.ones((2, 2, 2)))
    mask = save(tmp_path / "mask.nii.gz", np.ones((2, 2, 2)))

    assert estimate_fwhm_impl(in_file, mask, tmp_path) == [1.0, 2.0, 3.0, 2.5]
    assert "-ShowMeClassicFWHM" in seen["cmdline"]
