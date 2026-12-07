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
"""sMRI tasks and the anat_qc parent task"""

import tempfile
from pathlib import Path

from flyte.io import File

from mriqc_flyte._helpers import localize, new_workdir, run_interface, upload
from mriqc_flyte.env import anat_env


def conform_impl(in_file: str, cwd: str | Path) -> str:
    """Conform the input image (MRIQC's ``conform`` node).

    Drops a trailing fourth dimension of size one and reorients
    the array to RAS (array axes running towards the subject's Right, Anterior and Superior).

    Returns a path to the conformed image (`cwd/{prefix}_conformed{ext}`)
    """
    from mriqc.interfaces import ConformImage

    outputs = run_interface(ConformImage(check_dtype=False), cwd=cwd, in_file=in_file)
    return outputs["out_file"]


@anat_env.task
async def conform(in_file: File) -> File:
    """Conform the input scan, the first step of the sMRI workflow."""
    (in_path,) = await localize(in_file)
    cwd = new_workdir(tempfile.gettempdir(), "conform")
    out_path = conform_impl(in_path, cwd)
    return await upload(out_path)
