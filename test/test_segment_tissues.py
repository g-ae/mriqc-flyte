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
"""Tests for brain_tissue_segmentation workflow"""

import pytest

from mriqc_flyte._helpers import new_workdir
from mriqc_flyte.anat import segment_tissues_impl
from mriqc_flyte.testing import (
    TOLERANCES,
    assert_images_close,
    baseline_node,
    dice,
)


@pytest.mark.baseline
@pytest.mark.binaries
def test_segment_tissues(tmp_path):
    format_tpm_names = baseline_node("run-1", "brain_tissue_segmentation", "format_tpm_names")
    segmentation = baseline_node("run-1", "brain_tissue_segmentation", "segmentation")

    cwd = new_workdir(tmp_path, "segment_tissues")

    in_file = segmentation["inputs"]["intensity_images"][0]
    mask = segmentation["inputs"]["mask_image"]
    tpms = format_tpm_names["inputs"]["in_files"]

    out = segment_tissues_impl(
        in_file=in_file,
        mask=mask,
        tpms=tpms,
        nthreads=1,
        seeded=not segmentation["inputs"]["use_random_seed"],
        cwd=cwd,
    )

    # Label by label: a mean over the three tissues can hide one bad label
    for label in (1, 2, 3):
        overlap = dice(segmentation["outputs"]["classified_image"], out["segm"], label=label)
        assert overlap >= TOLERANCES["atropos"]["dice"]

    assert len(out["pvms"]) == 3
    for baseline_pvm, out_pvm in zip(
        segmentation["outputs"]["_traits_cache_posteriors"], out["pvms"], strict=True
    ):
        assert_images_close(
            baseline_pvm,
            out_pvm,
            rtol=TOLERANCES["atropos"]["rtol"],
            atol=TOLERANCES["atropos"]["atol"],
        )
