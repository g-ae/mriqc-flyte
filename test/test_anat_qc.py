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
    AnatQC,
    HeadMask,
    IQMFiles,
    Normalization,
    Registration,
    Reportlet,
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


def names(value):
    """The value, with each file replaced by its name, so that arguments compare with ``==``."""
    if isinstance(value, File):
        return Path(value.path).name
    if isinstance(value, list):
        return [names(item) for item in value]
    if isinstance(value, dict):
        return {key: names(item) for key, item in value.items()}
    if isinstance(
        value,
        (
            AnatInput,
            AnatSettings,
            AnatQC,
            SkullStrip,
            AirMasks,
            Segmentation,
            IQMFiles,
            Reportlet,
        ),
    ):
        return names(vars(value))
    return value


@pytest.mark.parametrize(
    ("random_seed", "seeded", "no_sub"), [(42, True, True), (None, False, False)]
)
def test_anat_qc_wiring_and_seeds(tmp_path, monkeypatch, random_seed, seeded, no_sub):
    """What each of the seven children receives, with all of them replaced, so CI runs it."""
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
            tpms=[file(f"tpm{i}.nii.gz") for i in range(3)],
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

    async def fake_upload_iqms(**kwargs):
        calls["upload_iqms"] = kwargs
        return "_id123"

    async def fake_anat_report(**kwargs):
        calls["anat_report"] = kwargs
        return [
            Reportlet(relpath="relpath/zoomed.svg", svg=file("zoomed.svg")),
            Reportlet(relpath="relpath/background.svg", svg=file("background.svg")),
        ]

    monkeypatch.setattr(anat, "conform", fake_conform)
    monkeypatch.setattr(anat, "skullstrip", fake_skullstrip)
    monkeypatch.setattr(anat, "spatial_normalization", fake_spatial_normalization)
    monkeypatch.setattr(anat, "head_mask", fake_head_mask)
    monkeypatch.setattr(anat, "air_masks", fake_air_masks)
    monkeypatch.setattr(anat, "segment_tissues", fake_segment_tissues)
    monkeypatch.setattr(anat, "compute_iqms", fake_compute_iqms)
    monkeypatch.setattr(anat, "upload_iqms", fake_upload_iqms)
    monkeypatch.setattr(anat, "anat_report", fake_anat_report)

    anatinput = AnatInput(
        in_file=file("in_file.nii.gz"),
        bids_relpath="sub-01/anat/sub-01_T2w.nii.gz",
        modality="T2w",
        metadata={},
        entities={},
    )
    # Test parallelization and set the seed of the parameterized test
    settings = AnatSettings(
        synthstrip_model="model.pt",
        omp_nthreads=3,
        random_seed=random_seed,
        no_sub=no_sub,
    )

    outputs = flyte.run(anat_qc, anat=anatinput, settings=settings).outputs()[0]

    assert names(calls["conform"]) == {"in_file": "in_file.nii.gz"}
    assert names(calls["skullstrip"]) == {
        "in_file": "conformed.nii.gz",
        "model": "model.pt",
        "nthreads": 3,
    }
    assert names(calls["spatial_normalization"]) == {
        "corrected": "corrected.nii.gz",
        "mask": "mask.nii.gz",
        "modality": "T2w",
        "settings": names(settings),
    }
    assert names(calls["head_mask"]) == {
        "corrected": "corrected.nii.gz",
        "mask": "mask.nii.gz",
        "tpms": ["tpm0.nii.gz", "tpm1.nii.gz", "tpm2.nii.gz"],
        "seed": settings.numpy_seed,  # None without random_seed
    }
    assert names(calls["air_masks"]) == {
        "conformed": "conformed.nii.gz",
        "head_mask": "head_mask.nii.gz",
        "fwd_xfm": "fwd_xfm.nii.gz",
    }
    assert names(calls["segment_tissues"]) == {
        "denoised": "denoised.nii.gz",
        "mask": "mask.nii.gz",
        "tpms": ["tpm0.nii.gz", "tpm1.nii.gz", "tpm2.nii.gz"],
        "nthreads": 3,
        "seeded": seeded,
    }
    assert names(calls["compute_iqms"]) == {
        "anat": names(anatinput),
        "conformed": "conformed.nii.gz",
        "skull": {
            "corrected": "corrected.nii.gz",
            "mask": "mask.nii.gz",
            "bias": "bias.nii.gz",
        },
        "head_mask": "head_mask.nii.gz",
        "air": {
            "hat": "hat.nii.gz",
            "air": "air.nii.gz",
            "art": "art.nii.gz",
            "rot": "rot.nii.gz",
        },
        "seg": {
            "segm": "segm.nii.gz",
            "pvms": ["pvm0.nii.gz", "pvm1.nii.gz", "pvm2.nii.gz"],
        },
        "tpms": ["tpm0.nii.gz", "tpm1.nii.gz", "tpm2.nii.gz"],
        "settings": names(settings),
    }
    assert names(calls["anat_report"]) == {
        "anat": names(anatinput),
        "in_ras": "conformed.nii.gz",
        "brainmask": "mask.nii.gz",
        "settings": names(settings),
    }

    uploaded = None if no_sub else {"in_iqms": "iqms.parquet", "settings": names(settings)}
    assert names(calls.get("upload_iqms")) == uploaded
    assert names(outputs) == {"iqms": "iqms.parquet", "sidecar": "sidecar.json"}
