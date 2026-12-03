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
"""AnatInput and the result dataclasses passed between tasks"""

import typing
from dataclasses import dataclass

from flyte.io import File


@dataclass(frozen=True)
class AnatInput:
    """One anatomical scan: its file, where it is in the BIDS dataset, and its BIDS details.

    Tasks can't change this metadata because it is frozen. Dicts inside the dataclass itself can be
    changed! (`metadata` and `entities`)
    """

    in_file: File
    """The input anatomical image file."""
    bids_relpath: str
    """Relative path to the root of the BIDS dataset."""
    modality: str
    """Indicates the type of anatomical MRI (either T1w or T2w)."""
    metadata: dict[str, typing.Any]
    """The MRI scan's metadata (including BIDS and other metadata)."""
    entities: dict[str, typing.Any]
    """The BIDS entities parsed from the file name (subject, session, run, etc.)."""
