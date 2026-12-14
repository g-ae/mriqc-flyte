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
"""Entry task looping over all inputs"""

import asyncio
import os
import shutil
from pathlib import Path

import flyte
from bids import BIDSLayout
from flyte.io import File

from mriqc_flyte.anat import anat_qc
from mriqc_flyte.env import anat_env
from mriqc_flyte.models import AnatInput, IQMFiles, anat_input_from_path
from mriqc_flyte.settings import AnatSettings

# MRIQC's query for the structural scans (Pointers), with T1w and T2w only: no FLAIR
ANAT_QUERY = {
    "datatype": "anat",
    "suffix": ["T1w", "T2w"],
    "extension": [".nii", ".nii.gz"],
    "part": ["mag", None],
}


def collect_inputs(bids_root: str | Path) -> list[AnatInput]:
    """Build an ``AnatInput`` for each scan of the dataset at ``bids_root`` that MRIQC takes.

    One layout for the whole dataset, indexed without the BIDS validator as MRIQC does. The
    query (``ANAT_QUERY``) is MRIQC's for T1w and T2w: either NIfTI extension, and magnitude
    images only (``part-mag`` or no ``part``). This port handles T1w and T2w only, so FLAIR
    scans are left out. The scans come sorted by path.
    """
    root = Path(bids_root)
    layout = BIDSLayout(root, validate=False)
    paths = sorted(layout.get(return_type="file", **ANAT_QUERY))
    # pybids returns absolute paths; anat_input_from_path() wants them relative to the root
    return [
        anat_input_from_path(root, str(Path(path).relative_to(layout.root)), layout)
        for path in paths
    ]


def iqm_relpaths(bids_relpath: str) -> tuple[str, str]:
    """Where MRIQC writes the IQM files of a scan, relative to the output folder.

    The scan's path in the dataset, with its extension (``.nii.gz`` or ``.nii``) replaced by
    ``+iqms.parquet`` for the table and ``+iqms.json`` for its sidecar, as MRIQC's
    ``IQMFileSink`` names them.
    """
    stem = bids_relpath.removesuffix("".join(Path(bids_relpath).suffixes))
    return f"{stem}+iqms.parquet", f"{stem}+iqms.json"


@anat_env.task
async def main(inputs: list[AnatInput], settings: AnatSettings, output_dir: str) -> list[IQMFiles]:
    """
    Gather ``anat_qc`` runs over the ``inputs`` list.

    If running locally, this task copies the ``+iqms`` output files to
    ``output_dir``.

    If running remotely, the task does not have access to the host's file system,
    so a file copy is not doable and the ``output_dir`` parameter is ignored.
    """
    outputs = await asyncio.gather(
        *[anat_qc(anat=anatinput, settings=settings) for anatinput in inputs]
    )

    iqm_files = [out.iqms for out in outputs]

    # copy result files to output_dir only if running locally
    if flyte.ctx().mode == "local":
        out = []
        for i, iqm in enumerate(iqm_files):
            file_names = iqm_relpaths(inputs[i].bids_relpath)
            output_path = Path(output_dir)

            file_names = (output_path / file_names[0], output_path / file_names[1])

            os.makedirs(file_names[0].parent, exist_ok=True)

            shutil.copyfile(iqm.iqms.path, file_names[0])
            shutil.copyfile(iqm.sidecar.path, file_names[1])

            out.append(
                IQMFiles(
                    iqms=File.from_local_sync(file_names[0]),
                    sidecar=File.from_local_sync(file_names[1]),
                )
            )
        iqm_files = out

    return iqm_files
