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
"""Tests for the MRIQC Flyte CLI."""

from pathlib import Path

import os

import pytest

from mriqc_flyte.cli import build_inputs


@pytest.mark.baseline
def test_build_inputs(tmp_path):
    baseline = os.getenv("MRIQC_FLYTE_BASELINE")

    argv = [
        str(Path(baseline) / "bids"),
        str(tmp_path),
        "participant",
        "-m",
        "T1w",
        "--participant-label",
        "50137",
        "--random-seed",
        "42",
    ]

    inputs, settings = build_inputs(argv)

    assert len(inputs) == 1
    assert inputs[0].bids_relpath == "sub-50137/anat/sub-50137_T1w.nii.gz"
    assert settings.random_seed == 42
