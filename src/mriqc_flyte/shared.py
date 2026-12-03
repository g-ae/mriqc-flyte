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

from flyte.io import File
from nipype.interfaces.ants import N4BiasFieldCorrection

from mriqc_flyte._helpers import localize, new_workdir, run_interface, upload
from mriqc_flyte.env import anat_env
from mriqc_flyte.models import SkullStrip


def n4_post_impl(in_file, mask, nthreads, cwd) -> dict:
    """Run the second N4 bias-field correction (MRIQC's ``post_n4`` node)"""
    out = run_interface(
        N4BiasFieldCorrection(),
        cwd=cwd,
        dimension=3,
        input_image=in_file,
        weight_image=mask,
        num_threads=nthreads,
        save_bias=True,
    )
    return {"corrected": out["output_image"], "bias": out["bias_image"]}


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
