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
"""Test for pre_n4 (synthstrip_wf) node."""

import pytest

from mriqc_flyte.shared import n4_pre_impl
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node


@pytest.mark.baseline
@pytest.mark.binaries
def test_n4_pre(tmp_path):
    node = baseline_node("run-1", "synthstrip_wf", "pre_n4")
    out = n4_pre_impl(node["inputs"]["input_image"], 1, tmp_path)
    rtol = TOLERANCES["n4"]["rtol"]
    assert_images_close(node["outputs"]["output_image"], out, rtol=rtol, atol=0)
