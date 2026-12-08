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
"""Tasks used by several workflows (skull-stripping)"""

import tempfile
from pathlib import Path

from flyte.io import File
from nipype.interfaces.ants import N4BiasFieldCorrection

from mriqc_flyte._helpers import localize, new_workdir, run_interface, upload
from mriqc_flyte.env import anat_env
from mriqc_flyte.models import SkullStrip


def n4_post_impl(in_file: str, mask: str, nthreads: int, cwd: str | Path) -> dict[str, str]:
    """Run the second N4 bias-field correction (MRIQC's ``post_n4`` node).

    The input is the clipped image (not the output of ``n4_pre``), and the SynthStrip mask is
    the weight image. Returns the paths of the corrected image and of the bias field, as
    ``corrected`` and ``bias``.
    """
    outputs = run_interface(
        N4BiasFieldCorrection(
            dimension=3,
            save_bias=True,
            num_threads=nthreads,
            n_iterations=[50] * 4,
            copy_header=True,
        ),
        cwd,
        input_image=in_file,
        weight_image=mask,
    )
    return {"corrected": outputs["output_image"], "bias": outputs["bias_image"]}


@anat_env.task
async def n4_post(in_file: File, mask: File, nthreads: int) -> SkullStrip:
    """Correct the clipped image again, weighted by the brain mask from SynthStrip."""
    in_path, mask_path = await localize(in_file, mask)
    cwd = new_workdir(tempfile.gettempdir(), "n4_post")
    out = n4_post_impl(in_path, mask_path, nthreads, cwd)
    return SkullStrip(
        corrected=await upload(out["corrected"]),
        mask=mask,
        bias=await upload(out["bias"]),
    )


def clip_intensity_impl(in_file: str, cwd: str | Path) -> str:
    """Clip the extreme intensities of the image (MRIQC's ``pre_clip``).

    The thresholds are the 10th and 99.9th percentiles of the positive voxels of a
    median-filtered copy, so that a few bright voxels don't set them. The image is clipped to
    them, rescaled to 0 to 255 and saved as ``int16``. Returns the path of ``clipped.nii.gz``.
    """
    from niworkflows.interfaces.nibabel import IntensityClip

    outputs = run_interface(IntensityClip(p_min=10, p_max=99.9), cwd=cwd, in_file=in_file)

    return outputs["out_file"]


@anat_env.task
async def clip_intensity(in_file: File) -> File:
    """Clip the conformed image, first of the skull-stripping steps."""
    (in_path,) = await localize(in_file)
    cwd = new_workdir(tempfile.gettempdir(), "clip_intensity")
    out_path = clip_intensity_impl(in_path, cwd)
    return await upload(out_path)
