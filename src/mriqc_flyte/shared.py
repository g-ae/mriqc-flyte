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
from mriqc_flyte.models import Reportlet, SkullStrip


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


def n4_pre_impl(in_file: str, nthreads: int, cwd: str | Path) -> str:
    """Run the first N4 bias-field correction (MRIQC's ``pre_n4`` node).

    The input is the clipped image from ``clip_intensity``, and the result only feeds
    SynthStrip. Returns the path of the corrected image. With ``nthreads=1``, as in the
    baseline, the result should be MRIQC's; more threads can change the last digits, since
    the order of the sums changes.
    """
    outputs = run_interface(
        N4BiasFieldCorrection(
            dimension=3,
            num_threads=nthreads,
            rescale_intensities=True,
            copy_header=True,
        ),
        cwd,
        input_image=in_file,
    )
    return outputs["output_image"]


@anat_env.task
async def n4_pre(in_file: File, nthreads: int) -> File:
    """Correct the bias field of the clipped image, before SynthStrip."""
    (in_path,) = await localize(in_file)
    cwd = new_workdir(tempfile.gettempdir(), "n4_pre")
    out_path = n4_pre_impl(in_path, nthreads, cwd)
    return await upload(out_path)


def synthstrip_impl(in_file: str, model: str, nthreads: int, cwd: str | Path) -> str:
    """Run SynthStrip on the bias-corrected image and return the brain mask.

    The interface reads its model path from mriqc.config when it is imported,
    fails when `FREESURFER_HOME` is not set. Model path must be passed explicitly.
    """
    # Imported here: MRIQC's module reads mriqc.config to find the default model
    from mriqc.interfaces.synthstrip import SynthStrip

    outputs = run_interface(
        SynthStrip(model=model, num_threads=nthreads), cwd=cwd, in_file=in_file
    )
    return outputs["out_mask"]


@anat_env.task
async def synthstrip(in_file: File, model: str, nthreads: int) -> File:
    """SynthStrip brain extraction"""
    (in_path,) = await localize(in_file)
    cwd = new_workdir(tempfile.gettempdir(), "synthstrip")
    out_path = synthstrip_impl(in_path, model=model, nthreads=nthreads, cwd=cwd)
    return await upload(out_path)


@anat_env.task
async def skullstrip(in_file: File, model: str, nthreads: int) -> SkullStrip:
    """Chain the skull-stripping steps (MRIQC's ``synthstrip_wf``).

    The clipped image goes to both N4 runs: ``n4_pre`` corrects it for SynthStrip, and
    ``n4_post`` corrects it again, weighted by SynthStrip's mask. MRIQC's ``final_masked``
    (the corrected image times the mask) is not ported: no workflow reads its output.
    """
    clipped = await clip_intensity(in_file=in_file)
    pre = await n4_pre(in_file=clipped, nthreads=nthreads)
    mask = await synthstrip(in_file=pre, model=model, nthreads=nthreads)
    return await n4_post(in_file=clipped, mask=mask, nthreads=nthreads)


def estimate_fwhm_impl(in_file, mask, cwd) -> list[float]:
    """Estimate the smoothness of the image inside the mask, with AFNI's 3dFWHMx.

    Returns four floats in mm, as MRIQC's ``_tofloat`` gives them: the FWHM along x, y and
    z, then AFNI's combined estimate. ``get_fwhmx()`` passes ``-ShowMeClassicFWHM``: without
    it, a recent AFNI prints the classic values as zeros.
    """
    from mriqc.workflows.utils import get_fwhmx

    fwhm = run_interface(
        get_fwhmx(),
        cwd=cwd,
        in_file=in_file,
        mask=mask,
    )

    return list(fwhm["fwhm"])


@anat_env.task
async def estimate_fwhm(in_file: File, mask: File) -> list[float]:
    """Estimate the smoothness of the image inside the brain mask (MRIQC's ``smoothness``)."""
    in_file, mask = await localize(in_file, mask)
    cwd = new_workdir(tempfile.gettempdir(), "estimate_fwhm")

    out = estimate_fwhm_impl(in_file, mask, cwd)

    return out


def reportlet_impl(
    in_file: str,
    bids_relpath: str,
    desc: str,
    cwd: str | Path,
    entities: dict[str, str] | None = None,
) -> str:
    """Copy a figure into ``<cwd>/reportlets``, named as MRIQC's ``ds_report_*`` nodes do.

    MRIQC's ``DerivativesDataSink`` builds the name from the scan's BIDS name, ``desc`` and
    the ``entities`` (dMRI adds ``bval``), in a ``figures`` folder: for
    ``sub-50137/anat/sub-50137_T1w.nii.gz`` and ``desc="zoomed"``, it is
    ``sub-50137/figures/sub-50137_desc-zoomed_T1w.svg``. The sink reads only the name of
    ``bids_relpath``, so the scan need not be there.

    Returns the copy's path relative to ``<cwd>/reportlets``.
    """
    from mriqc.interfaces import DerivativesDataSink

    reportlets_path = Path(cwd) / "reportlets"

    output = run_interface(
        DerivativesDataSink(
            base_directory=str(reportlets_path),
            desc=desc,
            datatype="figures",
            allowed_entities=tuple(entities or {}),
        ),
        cwd=cwd,
        in_file=in_file,
        source_file=bids_relpath,
        **(entities or {}),
    )

    return str(Path(output["out_file"]).relative_to(reportlets_path))


@anat_env.task
async def write_reportlet(
    svg: File, bids_relpath: str, desc: str, entities: dict[str, str] | None = None
) -> Reportlet:
    """Name a figure of the report as MRIQC does (``ds_report_zoomed``, for example).

    The sink copies the figure into a new folder of this task. Returns the copy, with its path
    under the report's ``reportlets/`` folder.
    """
    (svg_path,) = await localize(svg)

    cwd = new_workdir(tempfile.gettempdir(), "write_reportlet")

    relpath = reportlet_impl(
        in_file=svg_path, bids_relpath=bids_relpath, desc=desc, cwd=cwd, entities=entities
    )

    return Reportlet(relpath=relpath, svg=await upload(Path(cwd) / "reportlets" / relpath))


def plot_mosaic_impl(
    in_file: str,
    cwd: str | Path,
    bbox_mask: str | None = None,
    only_noise: bool = False,
    cmap: str = "Greys_r",
    view: list[str] | None = None,
) -> str:
    """Plot slices of ``in_file`` side by side in an SVG (nireports' ``PlotMosaic``).

    ``bbox_mask`` crops the slices to the mask's bounding box, ``only_noise`` stretches the
    contrast to show the noise in the air, and ``view`` lists the planes (``None`` keeps
    ``PlotMosaic``'s axial and sagittal). ``PlotMosaic`` always names its output
    ``mosaic.svg``, so give each call its own ``cwd``.
    """
    from nireports.interfaces import PlotMosaic

    outputs = run_interface(
        PlotMosaic(cmap=cmap),
        cwd=cwd,
        in_file=in_file,
        bbox_mask_file=bbox_mask,
        only_noise=only_noise,
        view=view,
    )
    return outputs["out_file"]
