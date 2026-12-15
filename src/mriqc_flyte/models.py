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

import os
import typing
from dataclasses import dataclass
from pathlib import Path

import nibabel as nb
import nibabel.filebasedimages
from bids import BIDSLayout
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


def anat_input_from_path(
    bids_root: str | Path, relpath: str, layout: BIDSLayout | None = None
) -> AnatInput:
    """Build an ``AnatInput`` for the file ``relpath`` of the BIDS dataset at ``bids_root``."""
    path = str(Path(bids_root) / relpath)
    if layout is None:
        layout = BIDSLayout(bids_root)
    # pybids returns a dict subclass (BIDSMetadata): store a plain dict
    metadata = dict(layout.get_metadata(path))
    entities = layout.parse_file_entities(path)

    # The same as MRIQC (mriqc/utils/misc.py, _file_meta_and_size)
    size = os.path.getsize(path) / (1024**3)
    metadata["FileSize"] = size
    metadata["FileSizeUnits"] = "GB"
    # nb.load(path).shape has a 4th axis for a series
    try:
        nii = nb.load(path)
        nifti_len = nii.shape[3]
    except nb.filebasedimages.ImageFileError:
        nifti_len = None
    except IndexError:  # shape has only 3 elements
        nifti_len = 1 if nii.dataobj.ndim == 3 else -1
    metadata["NumberOfVolumes"] = nifti_len

    return AnatInput(
        in_file=File.from_local_sync(path),
        bids_relpath=relpath,
        modality=entities["suffix"],
        metadata=metadata,
        entities=entities,
    )


@dataclass(frozen=True)
class SkullStrip:
    """The outputs of the skull-stripping (``n4_post``)."""

    corrected: File
    """The clipped image, bias-corrected with the brain mask as weight."""
    mask: File
    """The brain mask from SynthStrip, passed through unchanged."""
    bias: File
    """The estimated bias field."""


@dataclass(frozen=True)
class Registration:
    """The outputs of the registration to the template (``register``)."""

    fwd_xfm: File
    """The composite transform from the subject to the template."""
    inv_xfm: File
    """Its inverse, from the template to the subject."""
    report: File
    """The report of the registration (an SVG)."""


@dataclass(frozen=True)
class HeadMask:
    """The outputs of the HeadMask workflow (``head_mask``)"""

    head_mask: File
    """The mask of the whole head, scalp included."""
    denoised: File
    """The enhanced image within the brain mask, which Atropos segments."""


@dataclass(frozen=True)
class QI2:
    """The outputs of ``compute_qi2`` (MRIQC's ``ComputeQI2`` node)."""

    qi2: float
    """How well a theoretical noise distribution fits the background intensities."""
    plot: File
    """The plot of the fit (``qi2_plot.svg``), or MRIQC's placeholder ``error.svg``."""


@dataclass(frozen=True)
class IQMFiles:
    """The two files MRIQC writes for each scan (``write_iqms``)."""

    iqms: File
    """IQMs parquet table"""
    sidecar: File
    """IQMs JSON sidecar"""


@dataclass(frozen=True)
class Segmentation:
    """The outputs of the tissue segmentation workflow (``segment_tissues``)"""

    segm: File
    """The label map: 1 is CSF, 2 is GM, 3 is WM, 0 is outside the brain."""
    pvms: list[File]
    """The posteriors (partial-volume maps) of CSF, GM and WM, in that order."""


@dataclass(frozen=True)
class AirMasks:
    """The outputs of the AirMask workflow (``air_masks``)"""

    hat: File
    """Mask of air outside the head mask"""
    air: File
    """Mask of remaining voxels after artifacts"""
    art: File
    """Mask of voxels that are too bright to be noise"""
    rot: File
    """Output of RotationMask"""


@dataclass(frozen=True)
class Normalization:
    """The outputs of the SpatialNormalization workflow (``spatial_normalization``)"""

    xfm: Registration
    """The outputs of the registration to the template (``register``)"""
    tpms: list[File]
    """Tissue probability maps (``project_tpms``)"""


@dataclass(frozen=True)
class Reportlet:
    """A _reportlet_ is a small, atomic report that shows a single thing."""

    relpath: str
    """Where the report expects the figure, under its ``reportlets/`` folder"""
    svg: File
    """The figure (SVG)"""


@dataclass(frozen=True)
class Mosaics:
    """The outputs of the ``PlotMosaic`` interface nodes"""

    zoomed: File
    """Plot mosaic shows the brain, cropped to the bounding box of the brain mask"""
    background: File
    """Plot mosaic that stretches the contrast so that noise and artefacts become visible"""


@dataclass(frozen=True)
class AnatQC:
    """The outputs of ``anat_qc``"""

    iqms: IQMFiles
    """The IQM table and its sidecar (``compute_iqms``)"""
    reportlets: list[Reportlet]
    """The figures of the visual report (``anat_report``)"""
    html_report: File
    """The HTML file containing the report"""
