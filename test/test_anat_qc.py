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
"""Test for the ported anat_qc workflow"""

import os
from pathlib import Path

import flyte
import pytest

from mriqc_flyte.anat import anat_qc
from mriqc_flyte.models import anat_input_from_path
from mriqc_flyte.testing import assert_iqm_files_equal

RELPATH = "sub-50137/anat/sub-50137_T1w.nii.gz"


@pytest.mark.baseline
@pytest.mark.binaries
@pytest.mark.pipeline
def test_anat_qc(baseline_settings):
    baseline = Path(os.getenv("MRIQC_FLYTE_BASELINE"))
    anat = anat_input_from_path(baseline / "bids", RELPATH)

    outputs = (
        flyte.run(anat_qc, anat=anat, settings=baseline_settings).outputs()[0].iqms
    )

    baseline_out_data_root = baseline / "run-1" / "out" / "sub-50137" / "anat"
    baseline_filename = "sub-50137_T1w+iqms"

    assert_iqm_files_equal(
        expected_iqms=baseline_out_data_root / f"{baseline_filename}.parquet",
        expected_sidecar=baseline_out_data_root / f"{baseline_filename}.json",
        iqms=outputs.iqms.path,
        sidecar=outputs.sidecar.path,
    )
