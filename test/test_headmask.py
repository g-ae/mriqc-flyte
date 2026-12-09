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
"""Tests for functions in HeadMask sub-workflow."""

import pytest

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import head_mask_impl
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node, dice


@pytest.mark.baseline
def test_headmask(tmp_path):
    """
    Test the head mask workflow with inputs from the baseline nodes and compare with real outputs
    """
    # input nodes
    baseline_node_enhance = baseline_node("run-1", "HeadMaskWorkflow", "Enhance")
    baseline_node_grad = baseline_node("run-1", "HeadMaskWorkflow", "Grad")
    baseline_node_gradient_threshold = baseline_node(
        "run-1", "HeadMaskWorkflow", "GradientThreshold"
    )
    baseline_node_apply_mask = baseline_node("run-1", "HeadMaskWorkflow", "apply_mask")

    in_file = baseline_node_enhance["inputs"]["in_file"]
    brainmask = baseline_node_grad["inputs"]["brainmask"]
    wm_tpm = baseline_node_enhance["inputs"]["wm_tpm"]
    seed = baseline_node_enhance["inputs"]["seed"]

    cwd = new_workdir(tmp_path, "headmask")

    out = head_mask_impl(
        in_file=in_file,
        brainmask=brainmask,
        wm_tpm=wm_tpm,
        seed=seed,
        cwd=cwd,
    )

    assert_images_close(
        baseline_node_apply_mask["outputs"]["out_file"],
        out["denoised"],
        rtol=TOLERANCES["head_mask"]["rtol"],
        atol=0.0,
    )
    assert (
        dice(out["head_mask"], baseline_node_gradient_threshold["outputs"]["out_file"])
        >= TOLERANCES["head_mask"]["dice"]
    )
