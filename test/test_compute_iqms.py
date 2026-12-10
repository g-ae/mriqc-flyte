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
"""Tests for ComputeIQMs subworkflow"""

import os
from pathlib import Path

import flyte
import pytest
from flyte.io import File

from mriqc_flyte.anat import compute_iqms
from mriqc_flyte.models import (
    AirMasks,
    IQMFiles,
    Segmentation,
    SkullStrip,
    anat_input_from_path,
)
from mriqc_flyte.testing import assert_iqm_files_equal, baseline_node


@pytest.mark.baseline
@pytest.mark.binaries
def test_compute_iqms(baseline_settings):
    measures = baseline_node("run-1", "ComputeIQMs", "measures")["inputs"]
    harmonize = baseline_node("run-1", "ComputeIQMs", "harmonize")["inputs"]
    qi2 = baseline_node("run-1", "ComputeIQMs", "ComputeQI2")["inputs"]

    def file(path):
        return File.from_local_sync(path)

    baseline = Path(os.environ["MRIQC_FLYTE_BASELINE"])
    out: IQMFiles = flyte.run(
        compute_iqms,
        anat=anat_input_from_path(baseline / "bids", "sub-50137/anat/sub-50137_T1w.nii.gz"),
        conformed=file(measures["in_file"]),
        skull=SkullStrip(
            corrected=file(harmonize["in_file"]),
            mask=file(harmonize["brain_mask"]),
            bias=file(measures["in_bias"]),
        ),
        head_mask=file(measures["head_msk"]),
        air=AirMasks(
            hat=file(qi2["air_msk"]),  # MRIQC's QI2 calls the hat mask air_msk
            air=file(measures["air_msk"]),  # air, art and rot: from measures
            art=file(measures["artifact_msk"]),
            rot=file(measures["rot_msk"]),
        ),
        seg=Segmentation(
            segm=file(measures["in_segm"]),
            pvms=[file(pvm) for pvm in measures["in_pvms"]],
        ),  # a Segmentation from measures' in_segm and in_pvms
        tpms=[file(p) for p in measures["mni_tpms"]],
        settings=baseline_settings,
    ).outputs()[0]

    expected = baseline / "run-1/out/sub-50137/anat"
    file_name = "sub-50137_T1w+iqms"

    assert_iqm_files_equal(
        expected_iqms=expected / f"{file_name}.parquet",
        expected_sidecar=expected / f"{file_name}.json",
        iqms=out.iqms.path,
        sidecar=out.sidecar.path,
    )
