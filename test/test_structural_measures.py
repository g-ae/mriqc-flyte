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
"""Tests for the ``measures`` node in ``ComputeIQMs`` workflow"""

import pytest

from mriqc_flyte.anat import structural_measures_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node, compare_iqms


@pytest.mark.baseline
def test_structural_measures(tmp_path):
    node = baseline_node("run-1", "ComputeIQMs", "measures")
    inputs = node["inputs"]
    out = structural_measures_impl(
        in_file=inputs["in_file"],
        harmonized=inputs["in_noinu"],
        bias=inputs["in_bias"],
        head_mask=inputs["head_msk"],
        air_mask=inputs["air_msk"],
        art_mask=inputs["artifact_msk"],
        rot_mask=inputs["rot_msk"],
        segm=inputs["in_segm"],
        pvms=inputs["in_pvms"],
        tpms=inputs["mni_tpms"],
        fwhm=inputs["in_fwhm"],
        cwd=tmp_path,
    )
    assert out.keys() == node["outputs"]["out_qc"].keys()
    diffs = compare_iqms(node["outputs"]["out_qc"], out)
    worst = max(diffs, key=diffs.get)
    print(f"{len(diffs)} IQMs, largest relative difference {diffs[worst]:.3g} ({worst})")
    assert diffs[worst] <= TOLERANCES["structural_iqms"]["rtol"], worst
    assert isinstance(out["size_x"], int)
    assert isinstance(out["size_y"], int)
    assert isinstance(out["size_z"], int)
