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
"""Test MRIQC's ``PlotMosaicZoomed`` and ``PlotMosaicNoise`` nodes."""

import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import flyte
import pytest
from flyte.io import File

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import anat_mosaics
from mriqc_flyte.shared import plot_mosaic_impl
from mriqc_flyte.testing import baseline_node


def mosaic(svg: str) -> tuple[str, int, str]:
    """The size of a mosaic, and the number and digest of its slices.

    The size is the ``viewBox``: the baseline's SVGs have no ``width`` and ``height``. The
    slices are the PNG images the SVG embeds.
    """
    data = Path(svg).read_bytes()
    slices = re.findall(rb'image/png;base64,([^"]+)', data)
    digest = hashlib.sha256(b"".join(slices)).hexdigest()
    return ET.fromstring(data).get("viewBox"), len(slices), digest


@pytest.mark.baseline
def test_plot_mosaic_zoomed(tmp_path):
    baseline_zoomed = baseline_node("run-1", "anat_report_wf", "PlotMosaicZoomed")

    # in_file = conformed
    # bxbox_mask_file = synthstrip's brain_mask

    inputs = baseline_zoomed["inputs"]
    cwd = new_workdir(tmp_path, "PlotMosaicZoomed")
    out = plot_mosaic_impl(
        in_file=inputs["in_file"],
        cwd=cwd,
        bbox_mask=inputs["bbox_mask_file"],
        only_noise=inputs["only_noise"],
        cmap=inputs["cmap"],
        view=inputs["view"],
    )

    assert mosaic(out) == mosaic(baseline_zoomed["outputs"]["out_file"])


@pytest.mark.baseline
def test_plot_mosaic_noise(tmp_path):
    baseline_noise = baseline_node("run-1", "anat_report_wf", "PlotMosaicNoise")

    # in_file = conformed

    inputs = baseline_noise["inputs"]
    cwd = new_workdir(tmp_path, "PlotMosaicNoise")
    out = plot_mosaic_impl(
        in_file=inputs["in_file"],
        cwd=cwd,
        only_noise=inputs["only_noise"],
        cmap=inputs["cmap"],
        view=inputs["view"],
    )

    assert mosaic(out) == mosaic(baseline_noise["outputs"]["out_file"])


@pytest.mark.baseline
def test_anat_mosaics():
    """The task draws each mosaic with the parameters of its MRIQC node."""
    zoomed = baseline_node("run-1", "anat_report_wf", "PlotMosaicZoomed")
    noise = baseline_node("run-1", "anat_report_wf", "PlotMosaicNoise")

    out = flyte.run(
        anat_mosaics,
        in_ras=File.from_local_sync(zoomed["inputs"]["in_file"]),
        brainmask=File.from_local_sync(zoomed["inputs"]["bbox_mask_file"]),
    ).outputs()[0]

    assert mosaic(out.zoomed.path) == mosaic(zoomed["outputs"]["out_file"])
    assert mosaic(out.background.path) == mosaic(noise["outputs"]["out_file"])
