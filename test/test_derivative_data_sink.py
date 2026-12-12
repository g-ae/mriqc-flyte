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
"""Test the write_reportlet node (``DerivativesDataSink``)."""

from pathlib import Path

import flyte
import pytest
from flyte.io import File

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.shared import reportlet_impl, write_reportlet
from mriqc_flyte.testing import baseline_node


@pytest.mark.baseline
def test_derivative_data_sink_zoomed(tmp_path):
    """The baseline's zoomed mosaic gets the path and the bytes of MRIQC's copy."""
    mosaic = baseline_node("run-1", "anat_report_wf", "PlotMosaicZoomed")["outputs"]["out_file"]
    cwd = new_workdir(tmp_path, "reportlets")
    out = reportlet_impl(
        in_file=mosaic,
        bids_relpath="sub-50137/anat/sub-50137_T1w.nii.gz",
        desc="zoomed",
        cwd=cwd,
    )

    sink = baseline_node("run-1", "anat_report_wf", "ds_report_zoomed")
    expected = Path(sink["outputs"]["_traits_cache_out_file"][0])
    # sub-50137/figures/sub-50137_desc-zoomed_T1w.svg
    assert out == str(expected.relative_to(sink["inputs"]["base_directory"]))
    assert (Path(cwd) / "reportlets" / out).read_bytes() == expected.read_bytes()


def test_write_reportlet(tmp_path):
    """The task passes the entities to the sink and returns the sink's copy, with its path.

    It needs neither the baseline nor the binaries, so it runs on GitHub Actions.
    """
    svg = tmp_path / "mosaic.svg"
    svg.write_text("<svg/>")

    out = flyte.run(
        write_reportlet,
        svg=File.from_local_sync(str(svg)),
        bids_relpath="sub-01/dwi/sub-01_dwi.nii.gz",
        desc="heatmap",
        entities={"bval": "1000"},
    ).outputs()[0]

    assert out.relpath == "sub-01/figures/sub-01_desc-heatmap_bval-1000_dwi.svg"
    assert Path(out.svg.path).as_posix().endswith(f"/reportlets/{out.relpath}")
    assert Path(out.svg.path).read_text() == "<svg/>"
