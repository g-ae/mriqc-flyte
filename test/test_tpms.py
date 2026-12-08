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
"""Tests for MapNode tpms_std2t1w"""

import flyte
import pytest
from flyte.io import File

from mriqc_flyte.anat import project_tpms
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node


@pytest.mark.binaries
@pytest.mark.baseline
def test_project_tpms_task():
    node = baseline_node("run-1", "SpatialNormalization", "tpms_std2t1w")

    outputs = flyte.run(
        project_tpms,
        reference=File.from_local_sync(node["inputs"][0]["reference_image"]),
        inv_xfm=File.from_local_sync(node["inputs"][0]["transforms"][0]),
        template_id="MNI152NLin2009cAsym",
        ants_float=False,
    ).outputs()[0]

    for i in range(len(outputs)):
        assert_images_close(
            node["outputs"]["output_image"][i],
            outputs[i].path,
            rtol=TOLERANCES["project_tpms"]["rtol"],
            atol=0,
        )
