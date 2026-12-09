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
"""Tests for AirMask workflow"""

import pytest

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import air_masks_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node, dice


@pytest.mark.baseline
@pytest.mark.binaries
def test_air_mask(tmp_path):
    art_mask = baseline_node("run-1", "AirMaskWorkflow", "ArtifactMask")
    rot_mask = baseline_node("run-1", "AirMaskWorkflow", "RotationMask")
    cwd = new_workdir(tmp_path, "air_mask")

    inputs = art_mask["inputs"]
    outputs = air_masks_impl(
        in_file=inputs["in_file"],
        head_mask=inputs["head_mask"],
        fwd_xfm=inputs["ind2std_xfm"],
        cwd=cwd,
    )

    art_out = art_mask["outputs"]
    rot_out = rot_mask["outputs"]

    assert dice(art_out["out_hat_msk"], outputs["hat"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(art_out["out_art_msk"], outputs["art"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(art_out["out_air_msk"], outputs["air"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(rot_out["out_file"], outputs["rot"]) >= TOLERANCES["air_masks"]["dice"]
