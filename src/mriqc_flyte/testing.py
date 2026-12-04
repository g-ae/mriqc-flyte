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
from nipype.interfaces.base.support import Bunch
from nipype.interfaces.base.traits_extension import isdefined
from nipype.utils.filemanip import loadpkl


def _load(img):
    """Load a NIfTI path; pass a nibabel image through."""
    return nb.load(img) if isinstance(img, (str, os.PathLike)) else img


# Where the baseline was made, so where its result files say their inputs and outputs are
BASELINE_ROOT = "/baseline"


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
    A label set as `None` will do multi-label Dice coefficient:
        The Dice's values are calculated based on the volume of the label:
        Weight for label with volume of 20 : **1/20²**
        This penalizes low Dices much more than high ones.

    If `a` and `b` are empty, Dice coefficient is 1 because they are equal.

    A mask voxel is a representation of what the voxel in the image represents.
    Atropos gives us labels for the mask, 1 for CSF, 2 and 3 for gray and white matter respectively
    """
    data_a = np.asanyarray(_load(a).dataobj)
    data_b = np.asanyarray(_load(b).dataobj)

    if label is None:
        full_data = [*data_a.flatten(), *data_b.flatten()]
        present_labels = set(full_data)
        dices = []
        weights = []

        for current_label in present_labels:
            if current_label != 0:
                data_a_mask = data_a == current_label
                data_b_mask = data_b == current_label

                dices.append(_dice_single(data_a_mask, data_b_mask))
                weights.append(
                    1 / ((np.count_nonzero(data_a_mask) + np.count_nonzero(data_b_mask)) ** 2)
                )

        if not dices:
            # if no data is given
            return 1.0

        # apply weights
        return np.average(dices, weights=weights)

    else:
        return _dice_single(data_a == label, data_b == label)
