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
"""Test MRIQC's ``anat_report_wf``: the mosaics, saved as reportlets."""

import os
from pathlib import Path

import flyte
import pytest
from flyte.io import File
from test_plot_mosaic import mosaic

from mriqc_flyte.anat import anat_report
from mriqc_flyte.main import collect_inputs
from mriqc_flyte.settings import AnatSettings
from mriqc_flyte.testing import baseline_node


@pytest.mark.baseline
def test_anat_report():
    conformed = baseline_node("run-1", "synthstrip_wf", "pre_clip")["inputs"]["in_file"]
    brainmask = baseline_node("run-1", "synthstrip_wf", "synthstrip")["outputs"]["out_mask"]

    baseline = Path(os.getenv("MRIQC_FLYTE_BASELINE"))

    inputs = collect_inputs(baseline / "bids")
    inputs = [i for i in inputs if i.entities["subject"] == "50137"]
    outputs = flyte.run(
        anat_report,
        anat=inputs[0],
        in_ras=File.from_local_sync(conformed),
        brainmask=File.from_local_sync(brainmask),
        settings=AnatSettings(synthstrip_model="model.pt"),
    ).outputs()[0]

    reportlets = baseline / "run-1" / "work" / "reportlets"
    assert sorted(r.relpath for r in outputs) == sorted(
        str(p.relative_to(reportlets)) for p in reportlets.rglob("*.svg")
    )
    for reportlet in outputs:
        assert mosaic(reportlet.svg.path) == mosaic(reportlets / reportlet.relpath)
