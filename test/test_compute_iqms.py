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
    QI2,
    AirMasks,
    AnatInput,
    IQMFiles,
    Segmentation,
    SkullStrip,
    anat_input_from_path,
)
from mriqc_flyte.settings import AnatSettings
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


def test_compute_iqms_wiring(tmp_path, monkeypatch):
    """Which file goes where, with the five child tasks replaced, so CI runs it."""
    from mriqc_flyte import anat

    calls = {}

    def file(name):
        path = tmp_path / name
        path.touch()
        return File.from_local_sync(str(path))

    async def fake_estimate_fwhm(**kwargs):
        calls["fwhm"] = kwargs
        return [1.2, 5.2, 6.7, 4.0]

    async def fake_qi2(**kwargs):
        calls["qi2"] = kwargs
        return QI2(0.2, file("plot.svg"))

    async def fake_harmonize(**kwargs):
        calls["harmonize"] = kwargs
        return file("harmonized.nii.gz")

    async def fake_structural_measures(**kwargs):
        calls["measures"] = kwargs
        return {"a": 1, "b": 1.2, "c": 9.2}

    async def fake_write_iqms(**kwargs):
        calls["write_iqms"] = kwargs
        return IQMFiles(iqms=file("iqms.parquet"), sidecar=file("iqms.json"))

    monkeypatch.setattr(anat, "estimate_fwhm", fake_estimate_fwhm)
    monkeypatch.setattr(anat, "compute_qi2", fake_qi2)
    monkeypatch.setattr(anat, "harmonize", fake_harmonize)
    monkeypatch.setattr(anat, "structural_measures", fake_structural_measures)
    monkeypatch.setattr(anat, "write_iqms", fake_write_iqms)

    anatinput = AnatInput(
        in_file=file("in_file.nii.gz"),
        bids_relpath="bids",
        modality="T1w",
        metadata={},
        entities={},
    )
    conformed = file("conformed.nii.gz")
    skull = SkullStrip(
        corrected=file("corrected.nii.gz"),
        bias=file("bias.nii.gz"),
        mask=file("mask.nii.gz"),
    )
    head_mask = file("head_mask.nii.gz")
    air = AirMasks(
        hat=file("hat.nii.gz"),
        air=file("air.nii.gz"),
        art=file("art.nii.gz"),
        rot=file("rot.nii.gz"),
    )
    seg = Segmentation(segm=file("segm.nii.gz"), pvms=[file(f"pvm{i}.nii.gz") for i in range(3)])
    tpms = [file(f"tpm{i}.nii.gz") for i in range(3)]
    # Not the defaults: a value hard-coded in the task, or a setting passed to the wrong
    # argument, then fails the test
    settings = AnatSettings(synthstrip_model="model.pt", dsname="ds000030", debug=True)

    output = flyte.run(
        compute_iqms,
        anat=anatinput,
        conformed=conformed,
        skull=skull,
        head_mask=head_mask,
        air=air,
        seg=seg,
        tpms=tpms,
        settings=settings,
    ).outputs()[0]

    assert calls["fwhm"]["in_file"].path == str(tmp_path / "conformed.nii.gz")
    assert calls["fwhm"]["mask"].path == str(tmp_path / "mask.nii.gz")

    assert calls["qi2"]["in_file"].path == str(tmp_path / "conformed.nii.gz")
    assert calls["qi2"]["hat_mask"].path == str(tmp_path / "hat.nii.gz")

    assert calls["harmonize"]["in_file"].path == str(tmp_path / "corrected.nii.gz")
    assert calls["harmonize"]["brain_mask"].path == str(tmp_path / "mask.nii.gz")
    assert [p.path for p in calls["harmonize"]["seg"].pvms] == [p.path for p in seg.pvms]

    assert calls["measures"]["conformed"].path == str(tmp_path / "conformed.nii.gz")
    assert calls["measures"]["harmonized"].path == str(tmp_path / "harmonized.nii.gz")
    assert calls["measures"]["bias"].path == str(tmp_path / "bias.nii.gz")
    assert calls["measures"]["head_mask"].path == str(tmp_path / "head_mask.nii.gz")
    assert calls["measures"]["air_masks"].air.path == str(tmp_path / "air.nii.gz")
    assert calls["measures"]["air_masks"].art.path == str(tmp_path / "art.nii.gz")
    assert calls["measures"]["air_masks"].rot.path == str(tmp_path / "rot.nii.gz")
    assert calls["measures"]["segmentation"].segm.path == str(tmp_path / "segm.nii.gz")
    assert [p.path for p in calls["measures"]["segmentation"].pvms] == [p.path for p in seg.pvms]
    assert [t.path for t in calls["measures"]["tpms"]] == [t.path for t in tpms]

    assert calls["measures"]["fwhm"] == [1.2, 5.2, 6.7, 4.0]

    assert calls["write_iqms"]["anat"].in_file.path == str(tmp_path / "in_file.nii.gz")
    assert calls["write_iqms"]["iqms"] == {"a": 1, "b": 1.2, "c": 9.2}
    assert calls["write_iqms"]["qi2"] == 0.2
    assert calls["write_iqms"]["air_mask"].path == str(tmp_path / "air.nii.gz")
    assert calls["write_iqms"]["rot_mask"].path == str(tmp_path / "rot.nii.gz")
    assert calls["write_iqms"]["dsname"] == settings.dsname
    assert calls["write_iqms"]["debug"] == settings.debug

    assert isinstance(output, IQMFiles)
