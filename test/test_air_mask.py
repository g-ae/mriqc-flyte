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
"""Tests for AirMask workflow"""

import flyte
import nibabel as nb
import numpy as np
import pytest
from flyte.io import File
from nitransforms.linear import Affine

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import air_masks, air_masks_impl
from mriqc_flyte.testing import TOLERANCES, baseline_node, dice


@pytest.mark.baseline
def test_air_mask(tmp_path):
    art_mask = baseline_node("run-1", "AirMaskWorkflow", "ArtifactMask")
    rot_mask = baseline_node("run-1", "AirMaskWorkflow", "RotationMask")
    cwd = new_workdir(tmp_path, "air_mask")

    inputs = art_mask["inputs"]
    outputs = air_masks_impl(
        in_file=inputs["in_file"],
        head_mask=inputs["head_mask"],
        fwd_xfm=inputs["ind2std_xfm"],
        cwd=cwd,
    )

    art_out = art_mask["outputs"]
    rot_out = rot_mask["outputs"]

    assert dice(art_out["out_hat_msk"], outputs["hat"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(art_out["out_art_msk"], outputs["art"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(art_out["out_air_msk"], outputs["air"]) >= TOLERANCES["air_masks"]["dice"]
    assert dice(rot_out["out_file"], outputs["rot"]) >= TOLERANCES["air_masks"]["dice"]


def test_air_masks_synthetic(tmp_path):
    """The task on a small synthetic head. No baseline and no programs, so CI runs it."""
    # A sphere of 1000 in positive noise, a bright block in the air above it, and a corner
    # filled with zeros, as a rotated field of view leaves. 4 mm voxels and the origin at
    # -120 mm, so the template's landmarks (z = -14 mm) fall on slice 26.
    shape = (60, 60, 60)
    affine = np.diag([4.0, 4.0, 4.0, 1.0])
    affine[:3, 3] = -120
    head = ((np.indices(shape) - 30) ** 2).sum(0) <= 15**2
    block = (slice(4, 10), slice(4, 10), slice(48, 54))
    corner = np.zeros(shape, dtype=bool)
    corner[50:, 50:, :] = True
    data = np.abs(np.random.default_rng(0).normal(0, 10, shape))
    data[head] = 1000
    data[block] = 500
    data[corner] = 0

    conformed = tmp_path / "conformed.nii.gz"
    head_mask = tmp_path / "head_mask.nii.gz"
    nb.Nifti1Image(data.astype("float32"), affine).to_filename(conformed)
    nb.Nifti1Image(head.astype("uint8"), affine).to_filename(head_mask)
    # The identity: the template and the image share their coordinates
    fwd_xfm = tmp_path / "identity.tfm"
    Affine(np.eye(4)).to_filename(str(fwd_xfm), fmt="itk")

    out = flyte.run(
        air_masks,
        conformed=File.from_local_sync(str(conformed)),
        head_mask=File.from_local_sync(str(head_mask)),
        fwd_xfm=File.from_local_sync(str(fwd_xfm)),
    ).outputs()[0]
    masks = {
        name: np.asanyarray(nb.load(getattr(out, name).path).dataobj) > 0
        for name in ("hat", "air", "art", "rot")
    }

    # The hat is the air above the landmark slice: it has the block, and not the head
    assert masks["hat"][block].all()
    assert not (masks["hat"] & head).any()
    assert not masks["hat"][:, :, :26].any()
    # MRIQC 26.1.0 never flags an artefact: ArtifactMask sets the distance to the head to 0 in
    # the whole air (dist[~hmdata] = 0), then drops every voxel closer than 0.1. The port keeps
    # MRIQC's behaviour; if a newer MRIQC finds the block, this line fails.
    assert not masks["art"].any()
    np.testing.assert_array_equal(masks["air"], masks["hat"] & ~masks["art"])
    # The voxels at 0 or below, and only those, are the rotation mask
    np.testing.assert_array_equal(masks["rot"], corner)
