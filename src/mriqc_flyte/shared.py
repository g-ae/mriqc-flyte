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

from mriqc_flyte._helpers import localize, new_workdir, run_interface, upload
from mriqc_flyte.env import anat_env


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
