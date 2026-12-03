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
"""Test for N4BiasFieldCorrection node post_n4 (synthstrip_wf)."""

import pytest

from mriqc_flyte.shared import n4_post_impl
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node


@pytest.mark.baseline
@pytest.mark.binaries
def test_n4_post(tmp_path):
    node = baseline_node("run-1", "synthstrip_wf", "post_n4")
    print(node)
    inputs = node["inputs"]
    out = n4_post_impl(inputs["input_image"], inputs["weight_image"], 1, tmp_path)
    rtol = TOLERANCES["n4"]["rtol"]
    assert_images_close(
        out["corrected"],
        node["outputs"]["output_image"],
        rtol,
        1e-2,
    )
    assert_images_close(out["bias"], node["outputs"]["bias_image"], rtol, 1e-2)
