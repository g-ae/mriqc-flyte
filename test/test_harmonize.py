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
"""Tests for the Harmonize node from the ComputeIQMs workflow"""

from pathlib import Path

import flyte
import pytest
from flyte.io import File

from mriqc_flyte import anat
from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import harmonize, harmonize_impl
from mriqc_flyte.models import Segmentation
from mriqc_flyte.testing import (
    TOLERANCES,
    assert_images_close,
    baseline_node,
)


@pytest.mark.baseline
def test_harmonize(tmp_path):
    base = baseline_node("run-1", "ComputeIQMs", "harmonize")
    base_in = base["inputs"]
    cwd = new_workdir(tmp_path, "harmonize")

    outputs = harmonize_impl(
        in_file=base_in["in_file"],
        brain_mask=base_in["brain_mask"],
        wm_pvm=base_in["wm_mask"],
        cwd=cwd,
    )

    assert_images_close(
        base["outputs"]["out_file"],
        outputs["out_file"],
        rtol=TOLERANCES["numpy"]["rtol"],
        atol=0,
    )


def test_harmonize_takes_the_wm_map(tmp_path, monkeypatch):
    """The task gives Harmonize the last map (white matter), with the stand-in on CI."""
    seen = {}

    def file(name):
        path = tmp_path / name
        path.write_text(name)
        return File.from_local_sync(str(path))

    def fake_harmonize_impl(in_file, brain_mask, wm_pvm, cwd):
        seen.update(in_file=in_file, brain_mask=brain_mask, wm_pvm=wm_pvm)
        out = Path(cwd) / "harmonized.nii.gz"
        out.write_text("harmonized")
        return {"out_file": str(out)}

    monkeypatch.setattr(anat, "harmonize_impl", fake_harmonize_impl)
    seg = Segmentation(
        segm=file("segm.nii.gz"),
        pvms=[file("csf.nii.gz"), file("gm.nii.gz"), file("wm.nii.gz")],
    )
    flyte.run(
        harmonize, in_file=file("corrected.nii.gz"), seg=seg, brain_mask=file("mask.nii.gz")
    ).outputs()

    assert Path(seen["wm_pvm"]).read_text() == "wm.nii.gz"
    assert Path(seen["in_file"]).read_text() == "corrected.nii.gz"
    assert Path(seen["brain_mask"]).read_text() == "mask.nii.gz"
