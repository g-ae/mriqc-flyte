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
from flyte.io import File

from mriqc_flyte.anat import anat_qc
from mriqc_flyte.models import (
    AirMasks,
    AnatInput,
    HeadMask,
    IQMFiles,
    Normalization,
    Registration,
    Segmentation,
    SkullStrip,
    anat_input_from_path,
)
from mriqc_flyte.settings import AnatSettings
from mriqc_flyte.testing import assert_iqm_files_equal

RELPATH = "sub-50137/anat/sub-50137_T1w.nii.gz"


@pytest.mark.baseline
@pytest.mark.binaries
@pytest.mark.pipeline
def test_anat_qc(baseline_settings):
    baseline = Path(os.getenv("MRIQC_FLYTE_BASELINE"))
    anat = anat_input_from_path(baseline / "bids", RELPATH)

    outputs = flyte.run(anat_qc, anat=anat, settings=baseline_settings).outputs()[0]

    baseline_out_data_root = baseline / "run-1" / "out" / "sub-50137" / "anat"
    baseline_filename = "sub-50137_T1w+iqms"

    assert_iqm_files_equal(
        expected_iqms=baseline_out_data_root / f"{baseline_filename}.parquet",
        expected_sidecar=baseline_out_data_root / f"{baseline_filename}.json",
        iqms=outputs.iqms.path,
        sidecar=outputs.sidecar.path,
    )


def test_anat_qc_wiring_and_seeds(tmp_path, monkeypatch):
    from mriqc_flyte import anat

    calls = {}

    def file(name):
        path = tmp_path / name
        path.touch()
        return File.from_local_sync(str(path))

    async def fake_conform(**kwargs):
        calls["conform"] = kwargs
        return file("conformed.nii.gz")

    async def fake_skullstrip(**kwargs):
        calls["skullstrip"] = kwargs
        return SkullStrip(
            corrected=file("corrected.nii.gz"),
            mask=file("mask.nii.gz"),
            bias=file("bias.nii.gz"),
        )

    async def fake_spatial_normalization(**kwargs):
        calls["spatial_normalization"] = kwargs
        return Normalization(
            xfm=Registration(
                fwd_xfm=file("fwd_xfm.nii.gz"),
                inv_xfm=file("inv_xfm.nii.gz"),
                report=file("report"),
            ),
            tpms=[file("tpm")] * 3,
        )

    async def fake_head_mask(**kwargs):
        calls["head_mask"] = kwargs
        return HeadMask(head_mask=file("head_mask.nii.gz"), denoised=file("denoised.nii.gz"))

    async def fake_air_masks(**kwargs):
        calls["air_masks"] = kwargs
        return AirMasks(
            hat=file("hat.nii.gz"),
            air=file("air.nii.gz"),
            art=file("art.nii.gz"),
            rot=file("rot.nii.gz"),
        )

    async def fake_segment_tissues(**kwargs):
        calls["segment_tissues"] = kwargs
        return Segmentation(
            segm=file("segm.nii.gz"),
            pvms=[file(f"pvm{i}.nii.gz") for i in range(3)],
        )

    async def fake_compute_iqms(**kwargs):
        calls["compute_iqms"] = kwargs
        return IQMFiles(iqms=file("iqms.parquet"), sidecar=file("sidecar.json"))

    monkeypatch.setattr(anat, "conform", fake_conform)
    monkeypatch.setattr(anat, "skullstrip", fake_skullstrip)
    monkeypatch.setattr(anat, "spatial_normalization", fake_spatial_normalization)
    monkeypatch.setattr(anat, "head_mask", fake_head_mask)
    monkeypatch.setattr(anat, "air_masks", fake_air_masks)
    monkeypatch.setattr(anat, "segment_tissues", fake_segment_tissues)
    monkeypatch.setattr(anat, "compute_iqms", fake_compute_iqms)

    anatinput = AnatInput(
        in_file=file("in_file.nii.gz"),
        bids_relpath="bids",
        modality="T1w",
        metadata={},
        entities={},
    )
    # with random seed = 42
    settings = AnatSettings(synthstrip_model="model.pt", random_seed=42)
    ants_seed = settings.ants_seed
    numpy_seed = settings.numpy_seed

    flyte.run(anat_qc, anat=anatinput, settings=settings)

    assert calls["conform"]["in_file"].path == str(tmp_path / "in_file.nii.gz")
    assert calls["skullstrip"]["in_file"].path == str(tmp_path / "conformed.nii.gz")
    assert calls["spatial_normalization"]["corrected"].path == str(tmp_path / "corrected.nii.gz")
    assert calls["head_mask"]["corrected"].path == str(tmp_path / "corrected.nii.gz")
    assert calls["air_masks"]["conformed"].path == str(tmp_path / "conformed.nii.gz")
    assert calls["segment_tissues"]["denoised"].path == str(tmp_path / "denoised.nii.gz")
    assert calls["compute_iqms"]["conformed"].path == str(tmp_path / "conformed.nii.gz")

    # seeds
    assert calls["spatial_normalization"]["settings"].random_seed == 42
    assert calls["spatial_normalization"]["settings"].ants_seed == ants_seed
    assert calls["head_mask"]["seed"] == numpy_seed
    assert calls["segment_tissues"]["seeded"]

    # run again with seed = None
    settings = AnatSettings(synthstrip_model="model.pt", random_seed=None)
    flyte.run(anat_qc, anat=anatinput, settings=settings)

    # check seeds
    assert calls["spatial_normalization"]["settings"].random_seed is None
    assert calls["spatial_normalization"]["settings"].ants_seed is None
    assert calls["head_mask"]["seed"] is None
    assert not calls["segment_tissues"]["seeded"]
