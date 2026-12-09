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
"""Test MNI Registration (SpatialNormalization) from anat.py"""

import os

import pytest

from mriqc_flyte import anat
from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import register_impl
from mriqc_flyte.settings import AnatSettings
from mriqc_flyte.testing import TOLERANCES, baseline_node, compare_affines


@pytest.mark.baseline
@pytest.mark.binaries
def test_register(tmp_path):
    inputs = baseline_node("run-1", "SpatialNormalization", "SpatialNormalization")["inputs"]
    cwd = new_workdir(tmp_path, "SpatialNormalization")
    outputs = register_impl(
        moving=inputs["moving_image"],
        moving_mask=inputs["moving_mask"],
        modality=inputs["reference"],
        template_id=inputs["template"],
        flavor=inputs["flavor"],
        nthreads=inputs["num_threads"],
        ants_float=inputs["float"],
        seed=42,
        cwd=cwd,
    )
    assert os.path.exists(outputs["fwd_xfm"])
    assert os.path.exists(outputs["inv_xfm"])
    assert os.path.exists(outputs["report"])


def test_register_passes_the_template(tmp_path, monkeypatch):
    """The baseline used the default template, so only a stand-in can see this one."""
    seen = {}

    # The template may go to the constructor or to run_interface: look in both
    def run_interface(interface, cwd, **inputs):
        seen["template"] = inputs.get("template", interface.inputs.template)
        return {
            "composite_transform": "",
            "inverse_composite_transform": "",
            "out_report": "",
        }

    monkeypatch.setattr(anat, "run_interface", run_interface)
    monkeypatch.setattr(anat, "get_template", lambda *args, **kwargs: "mask.nii.gz")
    register_impl(
        "t1w",
        "mask",
        "T1w",
        "MNI152NLin6Asym",
        "fast",
        1,
        False,
        seed=None,
        cwd=tmp_path,
    )
    assert seen["template"] == "MNI152NLin6Asym"


@pytest.mark.baseline
@pytest.mark.binaries
def test_register_seeded(tmp_path):
    node = baseline_node("run-1", "SpatialNormalization", "SpatialNormalization")
    inputs = node["inputs"]
    seed = AnatSettings(synthstrip_model="unused", random_seed=42).ants_seed
    cwd = new_workdir(tmp_path, "SpatialNormalization")
    out = register_impl(
        moving=inputs["moving_image"],
        moving_mask=inputs["moving_mask"],
        modality=inputs["reference"],
        template_id=inputs["template"],
        flavor=inputs["flavor"],
        nthreads=inputs["num_threads"],
        ants_float=inputs["float"],
        seed=seed,
        cwd=cwd,
    )  # the arguments of A-07's test
    displacement, angle = compare_affines(
        node["outputs"]["composite_transform"],
        out["fwd_xfm"],
        node["outputs"]["reference_image"],
    )
    assert displacement == pytest.approx(0, rel=TOLERANCES["registration"]["displacement_mm"])
    assert angle == pytest.approx(0, abs=TOLERANCES["registration"]["rotation_deg"])
    assert os.environ.get("ANTS_RANDOM_SEED") is None
