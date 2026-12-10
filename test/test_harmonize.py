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
"""Tests for the Harmonize node from the ComputeIQMs workflow"""

import pytest

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import harmonize_impl
from mriqc_flyte.testing import (
    TOLERANCES,
    assert_images_close,
    baseline_node,
)


@pytest.mark.baseline
def test_harmonize(tmp_path):
    base = baseline_node("run-1", "ComputeIQMs", "harmonize")
    base_in = base["inputs"]
    cwd = new_workdir(tmp_path, "harmonize")

    outputs = harmonize_impl(
        in_file=base_in["in_file"],
        brain_mask=base_in["brain_mask"],
        wm_pvm=base_in["wm_mask"],
        cwd=cwd,
    )

    assert_images_close(
        base["outputs"]["out_file"],
        outputs["out_file"],
        TOLERANCES["numpy"]["rtol"],
        0.0,
    )
