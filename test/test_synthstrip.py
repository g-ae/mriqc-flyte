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
"""Test SynthStrip (synthstrip_wf) node."""

import pytest

from mriqc_flyte.shared import synthstrip_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node, dice


@pytest.mark.baseline
@pytest.mark.binaries
def test_synthstrip(tmp_path):
    node = baseline_node("run-1", "synthstrip_wf", "synthstrip")
    inputs = node["inputs"]
    out = synthstrip_impl(inputs["in_file"], inputs["model"], 1, tmp_path)
    overlap = dice(node["outputs"]["out_mask"], out)
    print(f"Dice {overlap}")  # pytest -s shows it
    assert overlap >= TOLERANCES["synthstrip"]["dice"]
