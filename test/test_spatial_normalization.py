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
"""Test Spatial Normalization workflow"""

import flyte
import pytest
from flyte.io import File

from mriqc_flyte import anat
from mriqc_flyte.anat import spatial_normalization
from mriqc_flyte.models import Normalization, Registration
from mriqc_flyte.settings import AnatSettings
from mriqc_flyte.testing import (
    TOLERANCES,
    assert_images_close,
    baseline_node,
    compare_affines,
)


@pytest.mark.baseline
@pytest.mark.binaries
def test_spatial_normalization(baseline_settings):
    spatialnormalization_baseline_node = baseline_node(
        "run-1", "SpatialNormalization", "SpatialNormalization"
    )
    tpms_std2t1w = baseline_node("run-1", "SpatialNormalization", "tpms_std2t1w")

    corrected = File.from_local_sync(spatialnormalization_baseline_node["inputs"]["moving_image"])
    mask = File.from_local_sync(spatialnormalization_baseline_node["inputs"]["moving_mask"])
    reference = spatialnormalization_baseline_node["inputs"]["reference"]

    out: Normalization = flyte.run(
        spatial_normalization,
        corrected=corrected,
        mask=mask,
        modality=reference,
        settings=baseline_settings,
    ).outputs()[0]

    displacement, angle = compare_affines(
        spatialnormalization_baseline_node["outputs"]["composite_transform"],
        out.xfm.fwd_xfm.path,
        spatialnormalization_baseline_node["outputs"]["reference_image"],
    )

    assert displacement == pytest.approx(0, abs=TOLERANCES["registration"]["displacement_mm"])
    assert angle == pytest.approx(0, abs=TOLERANCES["registration"]["rotation_deg"])

    assert len(out.tpms) == 3
    for baseline_tpm, out_tpm in zip(
        tpms_std2t1w["outputs"]["output_image"], out.tpms, strict=True
    ):
        assert_images_close(
            baseline_tpm,
            out_tpm.path,
            rtol=TOLERANCES["project_tpms"]["rtol"],
            atol=0,
        )


def test_spatial_normalization_wiring(tmp_path, monkeypatch):
    """Which file goes where, with the child tasks replaced, so CI runs it."""

    calls = {}

    def file(name):
        path = tmp_path / name
        path.touch()
        return File.from_local_sync(str(path))

    async def fake_register(**kwargs):
        calls["register"] = kwargs
        return Registration(
            fwd_xfm=file("fwd_xfm.h5"),
            inv_xfm=file("inv_xfm.h5"),
            report=file("report.svg"),
        )

    async def fake_project_tpms(**kwargs):
        calls["project_tpms"] = kwargs
        return [file("CSF.nii.gz"), file("GM.nii.gz"), file("WM.nii.gz")]

    monkeypatch.setattr(anat, "register", fake_register)
    monkeypatch.setattr(anat, "project_tpms", fake_project_tpms)

    corrected = file("corrected.nii.gz")
    mask = file("mask.nii.gz")
    # Not the defaults: a value hard-coded in the task, or a setting passed to the wrong
    # argument, then fails the test
    settings = AnatSettings(
        synthstrip_model="model.pt",
        template_id="MNI152NLin6Asym",
        omp_nthreads=3,
        ants_float=True,
        debug=True,
        random_seed=42,
    )
    out = flyte.run(
        spatial_normalization,
        corrected=corrected,
        mask=mask,
        modality="T2w",
        settings=settings,
    ).outputs()[0]

    assert calls["register"]["moving"].path == corrected.path
    assert calls["register"]["moving_mask"].path == mask.path
    assert calls["register"]["template_id"] == settings.template_id
    assert calls["register"]["seed"] == settings.ants_seed
    assert calls["register"]["modality"] == "T2w"
    assert calls["register"]["flavor"] == settings.registration_flavor
    assert calls["register"]["nthreads"] == settings.omp_nthreads
    assert calls["register"]["ants_float"] == settings.ants_float

    assert calls["project_tpms"]["reference"].path == corrected.path
    assert calls["project_tpms"]["template_id"] == settings.template_id
    assert calls["project_tpms"]["inv_xfm"].path == str(tmp_path / "inv_xfm.h5")
    assert calls["project_tpms"]["ants_float"] == settings.ants_float

    assert isinstance(out, Normalization)
