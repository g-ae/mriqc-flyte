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

from pathlib import Path

from bids import BIDSLayout

from mriqc_flyte.models import AnatInput, anat_input_from_path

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
