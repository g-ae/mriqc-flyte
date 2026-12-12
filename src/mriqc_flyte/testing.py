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
"""Comparators (images, masks, IQM files) and the baseline loader"""

import os
from pathlib import Path
from typing import Any

import nibabel as nb
import numpy as np
import pandas as pd
from nipype.interfaces.base.support import Bunch
from nipype.interfaces.base.traits_extension import isdefined
from nipype.utils.filemanip import loadpkl
from scipy.linalg import polar


def _load(img):
    """Load a NIfTI path; pass a nibabel image through."""
    return nb.load(img) if isinstance(img, (str, os.PathLike)) else img


# Where the baseline was made, so where its result files say their inputs and outputs are
BASELINE_ROOT = "/baseline"

# How close the port's outputs must be to MRIQC's, per kind of step: one entry each, with
# its reason. In the pinned image the port gives MRIQC's numbers; the margins are for
# another build of the image.
TOLERANCES = {
    # Steps that only use numpy (clipping, conforming): the same arithmetic, so rounding at most
    "numpy": {"rtol": 1e-6},
    # StructuralQC is numpy and scipy on the same inputs: the IQMs equal the baseline's
    "structural_iqms": {"rtol": 0.0},
    # N4 is an iterative fit: its last digits change with the ANTs build
    "n4": {"rtol": 1e-4},
    # SynthStrip is a neural network: the baseline runs give the same mask, but another PyTorch
    # or CPU can flip a few voxels at the edge of the brain. Expect 1.0 in the dev container.
    "synthstrip": {"dice": 0.999},
    # Seeded, on one thread, the registration gives the baseline's transform, so the margin is
    # for rounding in another build
    "registration": {"displacement_mm": 1e-6, "rotation_deg": 1e-6},
    # HeadMask workflow is deterministic (numpy and scipy only, seeded)
    # Exact match expected in dev container
    "head_mask": {"rtol": 0.0, "dice": 1.0},
    # Resampling Tissue probability maps (TPMs) is deterministic.
    # For the same inputs, we'll get the same result.
    "project_tpms": {"rtol": 0.0},
    # QI2 (numpy, scipy's chi2 fit and scikit-learn's KDE): identical between the baseline runs.
    # It fits 300,000 voxels drawn at random from the hat, so it is exact only because MRIQC
    # seeds numpy before drawing them (other seeds move it by up to 4% on the test T1w)
    "qi2": {"abs": 0.0},
    # 3dFWHMx writes its estimates as text with six significant digits, and the port reads the
    # same text: both baseline runs give identical values, so they match exactly
    "fwhm": {"rtol": 0.0},
    # seeded, the labels and posteriors are the baseline's in the dev container
    # the margin is for another ANTs build.
    "atropos": {"rtol": 1e-6, "atol": 1e-6, "dice": 0.999},
    # AirMask workflow is deterministic (numpy and scipy only, seeded)
    # Exact match expected in dev container
    "air_masks": {"dice": 1.0},
}


def find_result(work: str | Path, subworkflow: str, node: str) -> Path:
    """Return the one ``result_<node>.pklz`` under ``work`` with ``subworkflow`` above it."""
    work = Path(work)
    found = sorted(
        path
        for path in work.rglob(f"result_{node}.pklz")
        # Leave out the node's folder and the file: a node may share its workflow's name
        if subworkflow in path.relative_to(work).parts[:-2]
    )

    # Raise FileNotFoundError if no results
    if len(found) == 0:
        raise FileNotFoundError(f"No file named 'result_{node}.pklz' was found.")

    # Raise RuntimeError if several are found, and list them
    if len(found) > 1:
        raise RuntimeError("Too many files found: , ".join([str(p) for p in found]))

    return found[0]


def baseline_node(run: str, subworkflow: str, node: str) -> dict[str, Any]:
    """Load the result file of one node of the baseline, as inputs and outputs."""
    root = os.environ.get("MRIQC_FLYTE_BASELINE")
    if root != "/baseline":
        raise RuntimeError("Baseline environment variable must be set to '/baseline'.")

    result = loadpkl(find_result(Path(root, run, "work"), subworkflow, node))

    # A Bunch for the MapNode (.dictcopy()), an output spec otherwise (.get())
    if isinstance(result.outputs, Bunch):
        outputs = result.outputs.dictcopy()
    else:
        outputs = result.outputs.__dict__

    # Keep only defined values
    outputs_defined = {}
    for key in outputs:
        if isdefined(outputs[key]):
            outputs_defined[key] = outputs[key]

    return {
        "inputs": result.inputs,
        "outputs": outputs_defined,
    }


def assert_images_close(a, b, rtol: float, atol: float) -> None:
    """Assert that two images have the same shape and affine, and data within tolerance.

    ``a`` is the reference: each voxel must satisfy ``abs(b - a) <= atol + rtol * abs(a)``.
    """
    img_a, img_b = _load(a), _load(b)

    # compare shapes
    assert img_a.shape == img_b.shape, f"different shapes: {img_a.shape} and {img_b.shape}"

    # compare affines
    assert np.allclose(img_a.affine, img_b.affine), (
        f"different affines:\n{img_a.affine}\n{img_b.affine}"
    )

    # compare data
    np.testing.assert_allclose(
        img_a.get_fdata(), img_b.get_fdata(), rtol, atol, err_msg="different data"
    )


def _dice_single(a, b) -> float:
    """Internal function for dice computing.

    Expects `a` and `b` to be numpy masks in 1's and 0's."""
    denominator = np.count_nonzero(a != 0) + np.count_nonzero(b != 0)

    if denominator == 0:
        # no data, equal dices
        return 1.0

    return 2 * np.count_nonzero(np.logical_and(a, b)) / denominator


def dice(a, b, label: int | None = None) -> float:
    """Return the Dice coefficient of two masks, from 0 (disjoint) to 1 (identical).

    A voxel is in the mask when it is above 0, or, with ``label``, when it equals ``label``.
    Two empty masks give 1: they are identical.
    """
    data_a = np.asanyarray(_load(a).dataobj)
    data_b = np.asanyarray(_load(b).dataobj)
    if label is None:
        return _dice_single(data_a > 0, data_b > 0)
    return _dice_single(data_a == label, data_b == label)


def mean_dice(a, b, weighted: bool = False) -> float:
    """Return the mean Dice over the labels of two label maps (0 is the background).

    With ``weighted``, each label counts 1/N², N being its voxels in both maps, so small labels
    count more. Two maps without labels give 1. A test should check each label with
    ``dice(a, b, label)`` instead: a mean can hide a bad label.
    """
    data_a = np.asanyarray(_load(a).dataobj)
    data_b = np.asanyarray(_load(b).dataobj)
    labels = np.unique([data_a, data_b])  # Extract labels from both maps
    labels = labels[labels > 0]  # Drop label 0: it is the background
    if labels.size == 0:
        return 1.0
    dices, weights = [], []
    for label in labels:
        in_a, in_b = data_a == label, data_b == label
        dices.append(_dice_single(in_a, in_b))
        weights.append(1 / (np.count_nonzero(in_a) + np.count_nonzero(in_b)) ** 2)
    return float(np.average(dices, weights=weights if weighted else None))


def compare_iqms(
    iqms_a: str | Path | dict[str, Any], iqms_b: str | Path | dict[str, Any]
) -> dict[str, float]:
    """Return the relative difference of each numeric IQM, with ``iqms_a`` the reference.

    The difference is ``|b - a| / |a|``, or ``|b - a|`` when ``a`` is 0. Each argument is
    the path of a ``+iqms.parquet`` table or a dict of IQMs.
    """

    # if parameters are parquet paths
    if isinstance(iqms_a, str | Path):
        iqms_a = pd.read_parquet(iqms_a).to_dict(orient="records")[0]
    if isinstance(iqms_b, str | Path):
        iqms_b = pd.read_parquet(iqms_b).to_dict(orient="records")[0]

    out: dict[str, float] = {}

    # iterate on keys available in both iqms
    for key in iqms_a.keys() & iqms_b.keys():
        a, b = iqms_a[key], iqms_b[key]

        if isinstance(a, dict):
            nested_results = compare_iqms(a, b)

            # add nested_results to current out dict with prefix
            for key_n in nested_results:
                out[f"{key}_{key_n}"] = nested_results[key_n]
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            # |b - a| / |a|
            # or |b - a| is a == 0
            out[key] = abs(b - a) / abs(a) if a != 0 else abs(b - a)

    return out


def assert_iqm_files_equal(expected_iqms, expected_sidecar, iqms, sidecar) -> None:
    """Assert that two IQM outputs (``+iqms.parquet`` and ``+iqms.json``) are the same files.

    This function expects expected_iqms and iqms to be the Parquet paths and
    sidecar, expected_sidecar to be path to json."""
    if Path(iqms).read_bytes() != Path(expected_iqms).read_bytes():
        # Shows the first column that differs; if none does, fail anyway
        iqms = pd.read_parquet(iqms)
        expected_iqms = pd.read_parquet(expected_iqms)

        pd.testing.assert_frame_equal(iqms, expected_iqms, check_exact=True)

        raise AssertionError("Parquet files differ, no column found")

    # compare sidecars as text
    sidecar = Path(sidecar).read_bytes()
    expected_sidecar = Path(expected_sidecar).read_bytes()

    assert sidecar == expected_sidecar, f"different sidecars:\n{sidecar}\n{expected_sidecar}"


def compare_affines(a, b, reference) -> tuple[float, float]:
    """Compare two ITK affine transforms: how far apart they put the corners of an image.

    Returns the largest distance (mm) between where ``a`` and ``b`` put the corners of
    ``reference``, and the angle (degrees) of the rotation between them. A transform from the
    registration maps template points to subject points, so ``reference`` is the template's
    image (the node's ``reference_image``). The angle comes from the polar decomposition of
    ``A @ inv(B)``: its 3x3 part is a rotation times a stretch, and read from the trace
    directly, a 0.4% difference in scale would show as a 3-degree rotation.
    """
    from nitransforms.linear import Affine

    mat_a = Affine.from_filename(a, fmt="itk").matrix
    mat_b = Affine.from_filename(b, fmt="itk").matrix

    img = nb.load(reference)
    nx, ny, nz = img.shape[:3]
    # The eight corners as voxel indices, with a 1 appended, then in mm
    corners = np.array(
        [[i, j, k, 1] for i in (0, nx - 1) for j in (0, ny - 1) for k in (0, nz - 1)]
    )
    corners_mm = corners @ img.affine.T

    # The largest distance between where mat_a and where mat_b put a corner
    transfo_a = corners_mm @ mat_a.T
    transfo_b = corners_mm @ mat_b.T

    displacement = np.max(
        [np.linalg.norm(ta - tb) for (ta, tb) in zip(transfo_a, transfo_b, strict=False)]
    )

    # A @ inv(B) is a rotation times a stretch: keep the rotation
    rotation, _ = polar((mat_a @ np.linalg.inv(mat_b))[:3, :3])
    angle = np.degrees(np.acos(np.clip((np.linalg.trace(rotation) - 1) / 2, -1, 1)))
    return float(displacement), float(angle)
