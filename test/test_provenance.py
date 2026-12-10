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
"""Tests for the provenance node"""

import os
from pathlib import Path

import flyte
import pytest
from flyte.io import File

from mriqc_flyte.anat import write_iqms, write_iqms_impl
from mriqc_flyte.models import anat_input_from_path
from mriqc_flyte.testing import assert_iqm_files_equal, baseline_node

RELPATH = "sub-50137/anat/sub-50137_T1w.nii.gz"


@pytest.mark.baseline
def test_write_iqms(tmp_path):
    baseline = Path(os.environ["MRIQC_FLYTE_BASELINE"])
    anat = anat_input_from_path(baseline / "bids", RELPATH)
    iqms = baseline_node("run-1", "ComputeIQMs", "measures")["outputs"]["out_qc"]
    qi2 = baseline_node("run-1", "ComputeIQMs", "ComputeQI2")["outputs"]["qi2"]
    prov = baseline_node("run-1", "ComputeIQMs", "provenance")["inputs"]

    out = write_iqms_impl(
        in_file=prov["in_file"],
        bids_relpath=anat.bids_relpath,
        iqms=iqms,
        qi2=qi2,
        air_mask=prov["air_msk"],
        rot_mask=prov["rot_msk"],
        modality=anat.modality,
        metadata=anat.metadata,
        entities=anat.entities,
        dsname="<unset>",
        debug=False,
        cwd=tmp_path,
    )
    expected = baseline / "run-1/out/sub-50137/anat"
    assert_iqm_files_equal(
        expected / "sub-50137_T1w+iqms.parquet",
        expected / "sub-50137_T1w+iqms.json",
        out["iqms"],
        out["sidecar"],
    )


@pytest.mark.baseline
def test_write_iqms_flyte():
    baseline = Path(os.environ["MRIQC_FLYTE_BASELINE"])
    anat = anat_input_from_path(baseline / "bids", RELPATH)
    iqms = dict(baseline_node("run-1", "ComputeIQMs", "measures")["outputs"]["out_qc"])
    qi2 = baseline_node("run-1", "ComputeIQMs", "ComputeQI2")["outputs"]["qi2"]
    prov = baseline_node("run-1", "ComputeIQMs", "provenance")["inputs"]

    out = flyte.run(
        write_iqms,
        anat=anat,
        iqms=iqms,
        qi2=qi2,
        air_mask=File.from_local_sync(prov["air_msk"]),
        rot_mask=File.from_local_sync(prov["rot_msk"]),
        dsname="<unset>",
        debug=False,
    ).outputs()[0]

    expected = baseline / "run-1/out/sub-50137/anat"
    assert_iqm_files_equal(
        expected / "sub-50137_T1w+iqms.parquet",
        expected / "sub-50137_T1w+iqms.json",
        out.iqms.download_sync(),
        out.sidecar.download_sync(),
    )
