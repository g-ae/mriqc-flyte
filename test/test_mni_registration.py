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
"""Test MNI Registration (SpatialNormalization) from anat.py"""

import os

import flyte
import pytest
from flyte.io import File

from mriqc_flyte.anat import register
from mriqc_flyte.models import Registration
from mriqc_flyte.testing import baseline_node


@pytest.mark.baseline
@pytest.mark.binaries
def test_register(tmp_path):
    inputs = baseline_node("run-1", "SpatialNormalization", "SpatialNormalization")["inputs"]
    print(inputs)  # flavor, template, float, num_threads, the images, ...
    out: Registration = flyte.run(
        register,
        moving=File(path=inputs["moving_image"]),
        moving_mask=File(path=inputs["moving_mask"]),
        modality=inputs["reference"],
        template_id=inputs["template"],
        flavor=inputs["flavor"],
        nthreads=inputs["num_threads"],
        ants_float=inputs["float"],
    ).outputs()[0]
    assert os.path.exists(out.fwd_xfm.path)
    assert os.path.exists(out.inv_xfm.path)
    assert os.path.exists(out.report.path)
