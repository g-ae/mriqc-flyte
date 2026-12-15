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
"""Tests for the HTML report task"""

import os
import shutil
from pathlib import Path

import pytest

from mriqc_flyte.anat import individual_report_impl
from mriqc_flyte.main import collect_inputs


@pytest.mark.baseline
def test_html_report(tmp_path):
    """
    Test that the result from ``individual_report_impl`` is the same as the baseline's result.
    """
    baseline = Path(os.getenv("MRIQC_FLYTE_BASELINE"))
    bids_root = baseline / "bids"
    run1 = baseline / "run-1"
    collected = collect_inputs(bids_root)

    test_input = [c for c in collected if c.entities["subject"] == "50137"][0]

    reportlets = {
        str(svg.relative_to(run1 / "work" / "reportlets")): str(svg)
        for svg in (run1 / "work" / "reportlets").rglob("*.svg")
    }

    relpath = test_input.bids_relpath

    new_report = individual_report_impl(
        test_input.in_file.path,
        test_input.bids_relpath,
        tmp_path,
        str(run1 / "out" / Path(relpath).parent / "sub-50137_T1w+iqms.parquet"),
        str(run1 / "out" / Path(relpath).parent / "sub-50137_T1w+iqms.json"),
        reportlets,
        dsname="<unset>",
    )

    assert Path(new_report).read_text() == Path(run1 / "out" / "sub-50137_T1w.html").read_text()

    # The same scan as sub-01, in the same process: MRIQC builds its BIDS layout once per
    # process, and a report that reused the first layout would not find this scan
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    shutil.copyfile(test_input.in_file.path, renamed / "sub-01_T1w.nii.gz")
    shutil.copyfile(
        run1 / "out" / "sub-50137" / "anat" / "sub-50137_T1w+iqms.parquet",
        renamed / "sub-01_T1w+iqms.parquet",
    )
    sidecar = run1 / "out" / "sub-50137" / "anat" / "sub-50137_T1w+iqms.json"
    (renamed / "sub-01_T1w+iqms.json").write_text(sidecar.read_text().replace("50137", "01"))
    renamed_reportlets = {}
    for relpath, svg in reportlets.items():
        copy = renamed / Path(svg).name.replace("50137", "01")
        shutil.copyfile(svg, copy)
        renamed_reportlets[relpath.replace("50137", "01")] = str(copy)

    second_report = individual_report_impl(
        str(renamed / "sub-01_T1w.nii.gz"),
        "sub-01/anat/sub-01_T1w.nii.gz",
        tmp_path / "second",
        str(renamed / "sub-01_T1w+iqms.parquet"),
        str(renamed / "sub-01_T1w+iqms.json"),
        renamed_reportlets,
        dsname="<unset>",
    )

    expected = Path(run1 / "out" / "sub-50137_T1w.html").read_text().replace("50137", "01")
    assert Path(second_report).read_text() == expected
